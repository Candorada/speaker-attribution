"""PDNC-only fine-tuning with v2's validation decision rule and resumable CUDA state."""
import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

from safetensors.torch import save_file
import torch

from features import ROOT, file_hash, save_json
from ranker import tokenizer_from
from v2.model import CONTEXT, EVIDENCE, NAME, SLOTS
from v2.train import RULE, SEED, validate
from v3.features import DEV
from v3.frontend import SIGNAL_NAMES
from v3.model import EXPORT, UPSTREAM, initialize, input_arrays

OUT = EXPORT.parent
EPOCHS = 4
BATCH = 64
ENCODER_LR = 2e-5
HEAD_LR = 2e-4
SOURCES = ("v3/protocol.json", "v3/train.py", "v3/frontend.py", "v3/features.py", "v3/model.py",
           "v3/infer.py", "v2/model.py", "v2/train.py", "v2/frontend.py", "frontend.py", "features.py", "ranker.py")


def prepare(path, tok):
    buckets = [[] for _ in range(8)]
    books = set()
    with path.open(encoding="utf-8") as stream:
        while True:
            rows = []
            for line in stream:
                row = json.loads(line)
                rows.append(row)
                books.add(row["book"])
                if len(rows) == 256:
                    break
            if not rows:
                break
            xs = input_arrays(rows, tok)
            target = torch.zeros((len(rows), SLOTS + 1), dtype=torch.bool)
            matched = torch.tensor([r["matched"] for r in rows], dtype=torch.bool)
            untagged = torch.tensor([r["gold_type"] == "untagged" for r in rows], dtype=torch.bool)
            for i, row in enumerate(rows):
                for j, c in enumerate(row["candidates"]):
                    target[i, j + 1] = row["matched"] and c["id"] in row["gold_ids"]
            target[:, 0] = ~target[:, 1:].any(-1)
            for bucket, tensor in zip(buckets, (*xs, target, matched, untagged), strict=True):
                bucket.append(tensor)
    return tuple(torch.cat(ts).cuda() for ts in buckets), books


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    EXPORT.mkdir(parents=True, exist_ok=True)
    checkpoints = OUT / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    last = checkpoints / "last.pt"
    if (EXPORT / "decision.json").exists() or (OUT / "frozen.json").exists():
        raise FileExistsError("This run has already exported its selected model.")
    if last.exists() and not args.resume:
        raise FileExistsError("Use --resume to continue the existing fit.")
    started = time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = tokenizer_from(UPSTREAM)
    split_manifest = ROOT / "artifacts/manifest.json"
    manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
    paths = {split: DEV / f"{split}.jsonl" for split in ("train", "validation")}
    upstream_hash = file_hash(UPSTREAM / "model.safetensors")
    if json.loads((UPSTREAM / "decision.json").read_text(encoding="utf-8"))["checkpoint_sha256"] != upstream_hash:
        raise ValueError("Upstream checkpoint differs from its selected export.")
    for split, path in paths.items():
        meta = json.loads((DEV / f"{split}-meta.json").read_text(encoding="utf-8"))
        if meta["features_sha256"] != file_hash(path) or meta["frontend_sha256"] != file_hash(ROOT / "v3/frontend.py"):
            raise ValueError("Development features differ from their generation record.")
        if meta["source_sha256"] != file_hash(ROOT / f"data/processed/{split}.jsonl"):
            raise ValueError("Development books differ from their feature source.")
    signature = dict(seed=SEED, epochs=EPOCHS, batch=BATCH, encoder_lr=ENCODER_LR, head_lr=HEAD_LR,
                     criterion=RULE, upstream_sha256=upstream_hash, split_manifest_sha256=file_hash(split_manifest),
                     inputs={s: file_hash(p) for s, p in paths.items()}, sources={p: file_hash(ROOT / p) for p in SOURCES})
    train, train_books = prepare(paths["train"], tok)
    val, val_books = prepare(paths["validation"], tok)
    if train_books != set(manifest["splits"]["train"]) or val_books != set(manifest["splits"]["validation"]) or train_books & val_books:
        raise ValueError("PDNC split membership differs from the original split.")
    model = initialize(UPSTREAM, upstream=True).cuda()
    head = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([dict(params=model.encoder.parameters(), lr=ENCODER_LR),
                                   dict(params=head, lr=HEAD_LR)], weight_decay=.01)
    batches = math.ceil(len(train[0]) / BATCH)
    steps = batches * EPOCHS
    warmup = max(1, round(steps * .05))
    def schedule(step):
        if step < warmup:
            return max(.05, step / warmup)
        return .12 + .88 * (steps - step) / max(1, steps - warmup)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == torch.float16)
    epoch0, batch0, n, loss_sum, best_epoch, elapsed = 0, 0, 0, 0., 0, 0.
    history, best_key = [], (-1,)
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("The training signature differs from the checkpoint.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        epoch0, batch0, n, loss_sum = (state[k] for k in ("epoch", "next_batch", "n", "loss_sum"))
        best_epoch, best_key, elapsed, history = (state[k] for k in ("best_epoch", "best_key", "elapsed", "history"))
        del state
    torch.cuda.synchronize()
    prep_seconds = time.perf_counter() - started
    training_start = time.perf_counter()

    def runtime():
        return elapsed + time.perf_counter() - training_start

    def checkpoint(epoch, batch):
        stage = last.with_suffix(".pt.tmp")
        torch.save(dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch, next_batch=batch,
                        n=n, loss_sum=loss_sum, history=history, best_key=best_key, best_epoch=best_epoch,
                        rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(), elapsed=runtime()), stage)
        os.replace(stage, last)

    print(f"Prepared {len(train[0])} train, {len(val[0])} validation detections; {batches} batches/epoch.", flush=True)
    for epoch in range(epoch0, EPOCHS):
        model.train()
        order = torch.randperm(len(train[0]), generator=torch.Generator().manual_seed(SEED + epoch)).cuda()
        for b in range(batch0, batches):
            ix = order[b * BATCH:(b + 1) * BATCH]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=precision):
                logits = model(*(x[ix] for x in train[:5])).float()
                losses = logits.logsumexp(-1) - logits.masked_fill(~train[5][ix], -10000).logsumexp(-1)
                weights = (.5 + .5 * train[6][ix].float()) + .35 * train[7][ix].float()
                loss = (losses * weights).sum() / weights.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, batch {b}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1., error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            n += len(ix)
            loss_sum += len(ix) * loss.item()
            if (b + 1) % 200 == 0:
                checkpoint(epoch, b + 1)
                print(f"Epoch {epoch + 1}, batch {b + 1}, loss {loss_sum / n:.4f}", flush=True)
        key, primary, conservative = validate(model, val, BATCH)
        history.append(dict(epoch=epoch + 1, loss=loss_sum / n, primary=primary, conservative=conservative,
                            elapsed_seconds=runtime()))
        if key > best_key:
            best_epoch, best_key = epoch + 1, key
            target = checkpoints / f"epoch-{best_epoch}.safetensors"
            stage = target.with_suffix(".safetensors.tmp")
            save_file({k: p.detach().cpu().contiguous() for k, p in model.state_dict().items()}, str(stage))
            stage.replace(target)
        print(json.dumps(history[-1]), flush=True)
        batch0, n, loss_sum = 0, 0, 0.
        checkpoint(epoch + 1, 0)
    shutil.copyfile(checkpoints / f"epoch-{best_epoch}.safetensors", EXPORT / "model.safetensors")
    tok.save_pretrained(EXPORT)
    save_json(EXPORT / "config.json", dict(architecture="PerspectiveRanker", context=CONTEXT, candidates=SLOTS,
              name_tokens=NAME, evidence_tokens=EVIDENCE, signal_names=list(SIGNAL_NAMES),
              upstream_checkpoint="artifacts/v2/model", encoder=model.encoder.config.to_dict()))
    chosen = history[best_epoch - 1]
    decision = dict(epoch=best_epoch, threshold=chosen["primary"]["threshold"],
                    high_precision_threshold=chosen["conservative"]["threshold"],
                    primary=chosen["primary"], conservative=chosen["conservative"], criterion=RULE,
                    checkpoint_sha256=file_hash(EXPORT / "model.safetensors"), training_signature=signature)
    save_json(OUT / "training.json", dict(epochs=history, selected=decision, gpu=torch.cuda.get_device_name(),
              torch=torch.__version__, cuda=torch.version.cuda, precision=str(precision), updates=steps,
              parameters=sum(p.numel() for p in model.parameters()), train_rows=len(train[0]),
              validation_rows=len(val[0]), train_unknown=int(train[5][:, 0].sum()), train_matched=int(train[6].sum()),
              train_untagged=int(train[7].sum()), train_books=sorted(train_books), validation_books=sorted(val_books),
              prep_seconds=prep_seconds, train_validate_export_seconds=runtime(), untagged_loss_weight=1.35,
              unmatched_loss_weight=.5, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
              peak_reserved_bytes=torch.cuda.max_memory_reserved(), encoder_lr=ENCODER_LR, head_lr=HEAD_LR,
              weight_decay=.01, train_entity_mask_probability=.30, warmup_steps=warmup))
    save_json(EXPORT / "decision.json", decision)
    print(f"Selected epoch {best_epoch}, threshold {decision['threshold']:.6f}", flush=True)


if __name__ == "__main__":
    main()
