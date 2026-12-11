"""Fit MiniBERT using train books and freeze model and threshold on validation books."""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from fetch_minibert import MODEL, REVISION, digest, fetch
from ranker import CANDIDATES, CONTEXT, FEATURES, NAME, input_arrays, new_model, tokenizer_from


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "artifacts/checkpoints"
EXPORT = ROOT / "artifacts/model"
TRAINING_LOG = ROOT / "artifacts/training.json"
TARGET_PRECISION = .90
SEED = 41729


def json_write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def prepare(path, tokenizer, fitting):
    """Keep only integer arrays in memory after encoding a stream of source rows."""
    parts = [[] for _ in range(6)]
    books = set()
    rows = []

    def consume():
        if not rows:
            return
        arrays = input_arrays(rows, tokenizer)
        target = torch.zeros((len(rows), CANDIDATES + 1), dtype=torch.bool)
        matched = []
        for i, row in enumerate(rows):
            gold = set(row["gold_ids"])
            for j, candidate in enumerate(row["candidates"]):
                if candidate["id"] in gold and row["matched"]:
                    target[i, j+1] = True
            target[i, 0] = not target[i, 1:].any()
            matched.append(row["matched"])
        for buffers, array in zip(parts, (*arrays, target, torch.tensor(matched))):
            buffers.append(array)
        rows.clear()

    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            books.add(row["book"])
            if fitting and not row["matched"]:
                continue
            rows.append(row)
            if len(rows) == 256:
                consume()
    consume()
    if not parts[0]:
        raise ValueError(f"No usable rows in {path}")
    return tuple(torch.cat(buffers).cuda() for buffers in parts), books


def decision_from_validation(best_class, probability, correct):
    """Evaluate every distinct non-null confidence cutoff, respecting score ties."""
    named = best_class != 0
    available = int(named.sum())
    floor = min(available, max(30, math.ceil(.01 * len(best_class))))
    if not available:
        return (0, 0, 0), dict(threshold=1., correct=0, assigned=0, precision=0.,
                               coverage=0., min_assignments=floor, target_met=False)
    order = np.argsort(-probability[named], kind="stable")
    scores = probability[named][order]
    wins = np.cumsum(correct[named][order])
    endpoints = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    endpoints = endpoints[endpoints+1 >= floor]
    counts = endpoints+1
    hits = wins[endpoints]
    precision = hits/counts
    meets = precision >= TARGET_PRECISION
    if meets.any():
        eligible = np.flatnonzero(meets)
        j = max(eligible, key=lambda x: (hits[x], precision[x]))
        key = (1, int(hits[j]), float(precision[j]))
    else:
        # A lower confidence bound penalizes tiny apparently perfect subsets.
        z = 1.96
        lower = (precision + z*z/(2*counts) - z*np.sqrt(
            precision*(1-precision)/counts + z*z/(4*counts**2))) / (1 + z*z/counts)
        j = int(np.argmax(lower))
        key = (0, float(lower[j]), int(hits[j]))
    result = dict(threshold=float(scores[endpoints[j]]), correct=int(hits[j]), assigned=int(counts[j]),
                  precision=float(precision[j]), coverage=float(counts[j]/len(best_class)),
                  min_assignments=floor, target_met=bool(meets[j]))
    return key, result


@torch.inference_mode()
def validate(model, data, batch):
    inputs, target = data[:4], data[4]
    model.eval()
    all_prob = []
    for start in range(0, len(target), batch):
        x = [tensor[start:start+batch] for tensor in inputs]
        all_prob.append(model(*x).float().softmax(-1))
    distribution = torch.cat(all_prob)
    probability, best = distribution.max(-1)
    correct = target.gather(1, best.unsqueeze(1)).squeeze(1) & data[5]
    key, decision = decision_from_validation(best.cpu().numpy(), probability.cpu().numpy(), correct.cpu().numpy())
    decision.update(detections=len(target), matched=int(data[5].sum().item()))
    return key, decision


def write_last(model, optimizer, scheduler, scaler, epoch, batch_index, history, best_key,
               best_epoch, epoch_loss, epoch_count, elapsed, signature):
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 scaler=scaler.state_dict(), epoch=epoch, batch_index=batch_index, history=history,
                 best_key=best_key, best_epoch=best_epoch, epoch_loss=epoch_loss, epoch_count=epoch_count,
                 elapsed=elapsed, signature=signature, rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state())
    target = CHECKPOINT / "last.pt"
    temporary = target.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    os.replace(temporary, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        parser.error("epochs and batch must be positive")
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    EXPORT.mkdir(parents=True, exist_ok=True)
    pretrained = ROOT / "artifacts/pretrained"
    fetch(pretrained)
    tokenizer = tokenizer_from(pretrained)
    feature_dir = ROOT / "data/features"
    train_file, validation_file = [feature_dir / (split + ".jsonl") for split in ("train", "validation")]
    signature = dict(seed=SEED, epochs=args.epochs, batch=args.batch, upstream=REVISION,
                     train_sha256=digest(train_file), validation_sha256=digest(validation_file))
    prep_clock = time.perf_counter()
    train, train_books = prepare(train_file, tokenizer, True)
    validation, val_books = prepare(validation_file, tokenizer, False)
    if train_books & val_books:
        raise ValueError("Book leakage between training and validation")
    model = new_model(pretrained).to(device)
    backbone = list(model.encoder.parameters())
    heads = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([dict(params=backbone, lr=4e-5), dict(params=heads, lr=.0008)], weight_decay=.01)
    batches = math.ceil(len(train[0]) / args.batch)
    total_steps = batches * args.epochs
    warmup = max(1, round(total_steps * .05))

    def multiplier(step):
        if step < warmup:
            return max(.05, step / warmup)
        return .12 + .88 * (total_steps-step) / max(1, total_steps-warmup)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == torch.float16)
    start_epoch, next_batch, epoch_count, best_epoch = 0, 0, 0, 0
    elapsed, epoch_loss, best_key, history = 0., 0., (-1, 0, 0), []
    if args.resume:
        state = torch.load(CHECKPOINT / "last.pt", map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Inputs or hyperparameters differ from resumable checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start_epoch, next_batch, history = state["epoch"], state["batch_index"], state["history"]
        best_key, best_epoch = state["best_key"], state["best_epoch"]
        epoch_loss, epoch_count, elapsed = state["epoch_loss"], state["epoch_count"], state["elapsed"]
        del state
    else:
        if (CHECKPOINT / "last.pt").exists() or (EXPORT / "decision.json").exists():
            raise FileExistsError("Use --resume or move existing artifacts before a new training run")
    prep_seconds = time.perf_counter() - prep_clock
    print(f"Prepared {len(train[0])} train, {len(validation[0])} validation, {batches} batches/epoch", flush=True)
    torch.cuda.synchronize()
    clock = time.perf_counter()

    def runtime():
        return elapsed + time.perf_counter() - clock

    for epoch in range(start_epoch, args.epochs):
        generator = torch.Generator().manual_seed(SEED + epoch)
        order = torch.randperm(len(train[0]), generator=generator).to(device)
        model.train()
        for batch_index in range(next_batch, batches):
            indices = order[batch_index * args.batch:(batch_index+1) * args.batch]
            inputs = [array[indices] for array in train[:4]]
            target = train[4][indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=precision):
                logits = model(*inputs).float()
                gold_score = logits.masked_fill(~target, -10000.).logsumexp(-1)
                loss = (logits.logsumexp(-1) - gold_score).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, batch {batch_index}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if not torch.isfinite(nn_norm):
                raise FloatingPointError(f"Nonfinite gradient at epoch {epoch}, batch {batch_index}")
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            epoch_loss += loss.item()*len(indices)
            epoch_count += len(indices)
            if (batch_index+1) % 100 == 0:
                print(f"epoch {epoch+1}/{args.epochs} batch {batch_index+1}/{batches} "
                      f"loss {epoch_loss/epoch_count:.4f} elapsed {runtime():.1f}s", flush=True)
                write_last(model, optimizer, scheduler, scaler, epoch, batch_index+1, history, best_key,
                           best_epoch, epoch_loss, epoch_count, runtime(), signature)
        key, decision = validate(model, validation, args.batch)
        history.append(dict(epoch=epoch+1, loss=epoch_loss/epoch_count, validation=decision, elapsed_s=runtime()))
        if key > best_key:
            best_key, best_epoch = key, epoch+1
            # Epoch-specific file keeps resume consistent even if interrupted before updating last.pt.
            best_file = CHECKPOINT / f"epoch-{best_epoch}.safetensors"
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(best_file))
        print(json.dumps(history[-1]), flush=True)
        write_last(model, optimizer, scheduler, scaler, epoch+1, 0, history, best_key, best_epoch,
                   0., 0, runtime(), signature)
        epoch_loss, epoch_count, next_batch = 0., 0, 0
    import shutil
    shutil.copyfile(CHECKPOINT / f"epoch-{best_epoch}.safetensors", EXPORT / "model.safetensors")
    tokenizer.save_pretrained(EXPORT)
    json_write(EXPORT / "config.json", dict(architecture="SpeakerRanker", encoder=model.encoder.config.to_dict(),
               context_length=CONTEXT, max_candidates=CANDIDATES, name_length=NAME, feature_length=FEATURES,
               pretrained=MODEL, revision=REVISION))
    selected = history[best_epoch-1]["validation"]
    decision = dict(epoch=best_epoch, threshold=selected["threshold"], validation=selected,
                    criterion="Maximize correctly assigned validation detections at >=90% precision and "
                              ">=max(30,1% of detections) assignments (capped by available named predictions). "
                              "Fallback maximizes the 95% Wilson precision lower bound.",
                    checkpoint_sha256=digest(EXPORT / "model.safetensors"), training_signature=signature)
    report = dict(epochs=history, selected=decision, device=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, mixed_precision=str(precision), parameters=sum(p.numel() for p in model.parameters()),
                  train_rows=len(train[0]), train_unknown=int(train[4][:,0].sum().item()),
                  optimizer_updates=total_steps, train_books=sorted(train_books), validation_books=sorted(val_books),
                  prep_seconds=prep_seconds, train_validate_export_seconds=runtime(),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  backbone_lr=4e-5, head_lr=.0008, weight_decay=.01, warmup_steps=warmup, batch_size=args.batch)
    json_write(TRAINING_LOG, report)
    # Presence of decision.json marks a complete frozen export.
    json_write(EXPORT / "decision.json", decision)
    print(f"Frozen epoch {best_epoch}, threshold {decision['threshold']:.6f}", flush=True)


if __name__ == "__main__":
    main()
