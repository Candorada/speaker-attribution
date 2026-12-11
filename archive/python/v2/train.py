"""Fit the mention-aware ranker on PDNC train books and select on validation books."""
import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from features import file_hash, save_json
from fetch_minibert import MODEL, REVISION
from ranker import tokenizer_from
from v2.model import (ROOT, CONTEXT, SLOTS, NAME, EVIDENCE, SIGNAL_NAMES, from_pretrained, load_model,
                      input_arrays)


SEED = 407019
OUT = ROOT / "artifacts/v2"
FEATURES = ROOT / "data/v2-features"
RULE = ("Maximize correct named exact-group attributions at >=70% strict precision on PDNC validation, "
        "using at least max(30, 1% of all detections) assignments when available. Ties use untagged "
        "correct count, then precision. If no qualifying cutoff exists, maximize the 95% Wilson "
        "lower bound on precision. Apply the same ordering across checkpoints.")


def prepare(path, tokenizer, fitting, adapting):
    buffers = [[] for _ in range(8)]
    books = set()
    documents = set()
    rows = []

    def consume():
        if not rows:
            return
        x = input_arrays(rows, tokenizer)
        target = torch.zeros((len(rows), SLOTS + 1), dtype=torch.bool)
        matched = torch.tensor([r["matched"] for r in rows], dtype=torch.bool)
        untagged = torch.tensor([r["gold_type"] == "untagged" for r in rows], dtype=torch.bool)
        for i, row in enumerate(rows):
            gold = set(row["gold_ids"])
            for j, candidate in enumerate(row["candidates"]):
                target[i, j + 1] = row["matched"] and candidate["id"] in gold
            target[i, 0] = not target[i, 1:].any()
        for bucket, tensor in zip(buffers, (*x, target, matched, untagged), strict=True):
            bucket.append(tensor)
        rows.clear()

    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            books.add(row["book"])
            if adapting:
                digest = row.get("source_sha256", "")
                if (row.get("split") != ("train" if fitting else "validation")
                        or len(digest) != 64 or any(c not in "abcdef0123456789" for c in digest)):
                    raise ValueError(f"{path.name}: each author row must identify its split and source SHA-256.")
                documents.add(digest)
            if not fitting or row["matched"]:
                rows.append(row)
            if len(rows) == 256:
                consume()
    consume()
    if not buffers[0]:
        raise ValueError(f"No usable rows in {path}")
    return tuple(torch.cat(tensors).cuda() for tensors in buffers), books, documents


def select_cutoff(probs, correct, untagged, minimum_precision):
    """Include ties as a block. Strict precision counts assigned, unmatched detections as wrong."""
    winner = probs.argmax(1)
    named_rows = np.flatnonzero(winner)
    if not len(named_rows):
        return (0, 0., 0, 0, 0.), dict(threshold=1., assigned=0, correct=0, untagged_correct=0,
                                        precision=0., coverage=0., target_met=False)
    confidence = probs.max(1)
    order = named_rows[np.argsort(-confidence[named_rows], kind="stable")]
    thresholds = confidence[order]
    endpoints = np.flatnonzero(np.r_[thresholds[:-1] != thresholds[1:], True])
    floor = min(len(order), max(30, math.ceil(.01 * len(probs))))
    endpoints = endpoints[endpoints + 1 >= floor]
    n = endpoints + 1
    hits = np.cumsum(correct[order])[endpoints]
    untag = np.cumsum((correct & untagged)[order])[endpoints]
    precision = hits / n
    qualified = precision >= minimum_precision
    z = 1.96
    lower = (precision + z*z/(2*n) - z*np.sqrt(precision*(1-precision)/n + z*z/(4*n*n))) / (1 + z*z/n)
    keys = [(int(qualified[i]), 0. if qualified[i] else float(lower[i]), int(hits[i]),
             int(untag[i]), float(precision[i])) for i in range(len(endpoints))]
    j = max(range(len(keys)), key=keys.__getitem__)
    return keys[j], dict(threshold=float(thresholds[endpoints[j]]), assigned=int(n[j]), correct=int(hits[j]),
                         untagged_correct=int(untag[j]), target_met=bool(qualified[j]), min_assignments=floor,
                         precision=float(precision[j]), coverage=float(n[j]/len(probs)))


@torch.inference_mode()
def validate(model, data, batch):
    model.eval()
    chunks = []
    for start in range(0, len(data[0]), batch):
        logits = model(*(array[start:start+batch] for array in data[:5]))
        chunks.append(logits.float().softmax(-1))
    probs = torch.cat(chunks)
    winner = probs.argmax(1)
    correct = data[5].gather(1, winner[:, None]).squeeze(1) & data[6] & winner.ne(0)
    p, right, untag = (t.cpu().numpy() for t in (probs, correct, data[7]))
    key, primary = select_cutoff(p, right, untag, .70)
    _, conservative = select_cutoff(p, right, untag, .90)
    return key, primary, conservative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--adapt-from", type=Path, help="Frozen v2-compatible model to fine-tune on reviewed author data.")
    parser.add_argument("--data-dir", type=Path, help="Directory holding author train.jsonl and validation.jsonl.")
    parser.add_argument("--run-dir", type=Path, help="Separate destination for this author-specific run.")
    args = parser.parse_args()
    if min(args.epochs, args.batch) <= 0:
        parser.error("Provide positive epochs and batch size.")
    adapting = args.adapt_from is not None
    if any([adapting, args.data_dir is not None, args.run_dir is not None]) and not all(
        [adapting, args.data_dir is not None, args.run_dir is not None]
    ):
        parser.error("Use --adapt-from, --data-dir and --run-dir together.")
    out = args.run_dir.resolve() if adapting else OUT
    export = out / "model"
    checkpoint_dir = out / "checkpoints"
    if adapting and (out == OUT or export == args.adapt_from.resolve()):
        raise ValueError("Author training requires a separate run directory.")
    if (export / "decision.json").exists():
        raise FileExistsError("This frozen run is complete.")
    last = checkpoint_dir / "last.pt"
    if last.exists() and not args.resume:
        raise FileExistsError("Run --resume to continue the existing fit.")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    clock = time.perf_counter()
    export.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pre = args.adapt_from.resolve() if adapting else ROOT / "artifacts/pretrained"
    if adapting:
        initial = json.loads((pre / "decision.json").read_text(encoding="utf-8"))
        if initial["checkpoint_sha256"] != file_hash(pre / "model.safetensors"):
            raise ValueError("Starting weights differ from selected model.")
    tok = tokenizer_from(pre)
    assert tok.mask_token_id == 103
    source_dir = args.data_dir if adapting else FEATURES
    paths = {s: source_dir / (s + ".jsonl") for s in ("train", "validation")}
    source_files = [Path(__file__), ROOT / "v2/model.py", ROOT / "v2/frontend.py"]
    signature = dict(seed=SEED, batch=args.batch, epochs=args.epochs, criterion=RULE,
                     upstream_revision=REVISION, run_type="author_adaptation" if adapting else "pdnc",
                     upstream_sha256=file_hash(pre / ("model.safetensors" if adapting else "pytorch_model.bin")),
                     split_manifest_sha256=file_hash(ROOT / "artifacts/manifest.json"),
                     inputs={s: file_hash(p) for s, p in paths.items()},
                     sources={p.name: file_hash(p) for p in source_files})
    train, train_books, train_docs = prepare(paths["train"], tok, True, adapting)
    val, val_books, val_docs = prepare(paths["validation"], tok, False, adapting)
    if adapting:
        if train_docs & val_docs:
            raise ValueError("The same author chapter appears in train and validation.")
        if list(SIGNAL_NAMES) != json.loads((pre / "config.json").read_text(encoding="utf-8"))["signal_names"]:
            raise ValueError("Author preprocessing differs from the selected model.")
        model, _ = load_model(str(pre), "cuda")
    else:
        manifest = json.loads((ROOT / "artifacts/manifest.json").read_text(encoding="utf-8"))
        if train_books != set(manifest["splits"]["train"]) or val_books != set(manifest["splits"]["validation"]):
            raise ValueError("Book membership differs from the original split.")
        model = from_pretrained(pre).cuda()
    encoder_lr, head_lr = (1e-5, 1e-4) if adapting else (5e-5, 6e-4)
    head = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([dict(params=model.encoder.parameters(), lr=encoder_lr),
                                   dict(params=head, lr=head_lr)], weight_decay=.01)
    batches = math.ceil(len(train[0]) / args.batch)
    total_steps = batches * args.epochs
    warm = max(1, round(total_steps * .05))
    def lr(step):
        if step < warm:
            return max(.05, step / warm)
        return .12 + .88 * (total_steps - step) / max(1, total_steps - warm)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == torch.float16)
    epoch0, batch0, best_epoch, n, loss_sum = 0, 0, 0, 0, 0.
    history, best_key, elapsed = [], (-1,), 0.
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if signature != state["signature"]:
            raise ValueError("Checkpoint inputs or settings differ from this run.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        epoch0, batch0 = state["epoch"], state["next_batch"]
        history, best_epoch, best_key = state["history"], state["best_epoch"], tuple(state["best_key"])
        n, loss_sum, elapsed = state["n"], state["loss_sum"], state["elapsed"]
        del state
    torch.cuda.synchronize()
    prep = time.perf_counter() - clock
    run_clock = time.perf_counter()
    def runtime():
        return elapsed + time.perf_counter() - run_clock
    def checkpoint(epoch, next_batch):
        stage = last.with_suffix(".pt.tmp")
        torch.save(dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                        next_batch=next_batch, n=n, loss_sum=loss_sum, history=history, best_key=best_key,
                        best_epoch=best_epoch, rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(),
                        elapsed=runtime()), stage)
        os.replace(stage, last)

    print(f"Prepared {len(train[0])} train, {len(val[0])} validation groups; {batches} batches/epoch.", flush=True)
    for epoch in range(epoch0, args.epochs):
        model.train()
        order = torch.randperm(len(train[0]), generator=torch.Generator().manual_seed(SEED + epoch)).cuda()
        for k in range(batch0, batches):
            ix = order[k*args.batch:(k+1)*args.batch]
            target = train[5][ix]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=precision):
                logits = model(*(array[ix] for array in train[:5])).float()
                correct_score = logits.masked_fill(~target, -10000).logsumexp(-1)
                losses = logits.logsumexp(-1) - correct_score
                weights = 1 + .35 * train[7][ix].float()
                loss = (losses * weights).sum() / weights.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in epoch {epoch}, batch {k}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1., error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            n += len(ix)
            loss_sum += len(ix) * loss.item()
            if (k + 1) % 200 == 0:
                checkpoint(epoch, k+1)
                print(f"Epoch {epoch+1}, batch {k+1}: loss {loss_sum/n:.4f}, {runtime():.1f}s", flush=True)
        key, primary, strict = validate(model, val, args.batch)
        history.append(dict(epoch=epoch+1, loss=loss_sum/n, primary=primary, conservative=strict,
                            elapsed_s=runtime()))
        if key > best_key:
            best_key, best_epoch = key, epoch+1
            stage = checkpoint_dir / f"epoch-{best_epoch}.safetensors.tmp"
            save_file({k: p.detach().cpu().contiguous() for k, p in model.state_dict().items()}, str(stage))
            os.replace(stage, stage.with_suffix(""))
        print(json.dumps(history[-1]), flush=True)
        n, loss_sum, batch0 = 0, 0., 0
        checkpoint(epoch+1, 0)
    shutil.copyfile(checkpoint_dir / f"epoch-{best_epoch}.safetensors", export / "model.safetensors")
    tok.save_pretrained(export)
    save_json(export / "config.json", dict(architecture="MentionRanker", context=CONTEXT, candidates=SLOTS,
              name_tokens=NAME, evidence_tokens=EVIDENCE, signal_names=list(SIGNAL_NAMES),
              upstream=MODEL, revision=REVISION, encoder=model.encoder.config.to_dict()))
    selected = history[best_epoch - 1]
    decision = dict(epoch=best_epoch, threshold=selected["primary"]["threshold"],
                    high_precision_threshold=selected["conservative"]["threshold"],
                    primary=selected["primary"], conservative=selected["conservative"], criterion=RULE,
                    checkpoint_sha256=file_hash(export / "model.safetensors"), training_signature=signature)
    save_json(out / "training.json", dict(epochs=history, selected=decision, gpu=torch.cuda.get_device_name(),
              torch=torch.__version__, cuda=torch.version.cuda, precision=str(precision),
              parameters=sum(p.numel() for p in model.parameters()), updates=total_steps,
              train_rows=len(train[0]), validation_rows=len(val[0]), train_unknown=int(train[5][:,0].sum()),
              train_untagged=int(train[7].sum()), train_books=sorted(train_books), validation_books=sorted(val_books),
              prep_seconds=prep, train_validate_export_seconds=runtime(),
              peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
              train_documents=sorted(train_docs), validation_documents=sorted(val_docs),
              encoder_lr=encoder_lr, head_lr=head_lr, weight_decay=.01, untagged_loss_weight=1.35,
              train_entity_mask_probability=.30, warmup_steps=warm))
    save_json(export / "decision.json", decision)
    print(f"Selected epoch {best_epoch}, threshold {decision['threshold']:.6f}", flush=True)


if __name__ == "__main__":
    main()
