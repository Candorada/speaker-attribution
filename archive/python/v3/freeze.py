"""Verify the selected export on PDNC validation and lock its complete runtime inputs."""
import json
from pathlib import Path

import numpy as np

from features import ROOT, file_hash, save_json
from v2.train import select_cutoff
from v3.features import DEV
from v3.frontend import SCENE_SIGNALS, SIGNAL_NAMES
from v3.infer import score
from v3.model import EXPORT, UPSTREAM
from v3.train import OUT, SOURCES


LOCK = OUT / "frozen.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def files():
    paths = [ROOT / p for p in SOURCES]
    paths += [ROOT / "v3/freeze.py", ROOT / "artifacts/manifest.json", OUT / "training.json",
              UPSTREAM / "model.safetensors", UPSTREAM / "decision.json", UPSTREAM / "config.json",
              OUT / "validation.json"]
    paths += sorted(p for p in EXPORT.iterdir() if p.is_file())
    for s in ("train", "validation"):
        paths.extend([ROOT / f"data/processed/{s}.jsonl", DEV / f"{s}.jsonl", DEV / f"{s}-meta.json"])
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths}


def verify_freeze():
    if read(LOCK)["files"] != files():
        raise RuntimeError("The v3 experiment differs from its freeze record.")


def probabilities(rows, device):
    # Score the runtime representation. Drop all annotation and gold fields.
    inputs = [{k: row[k] for k in ("context", "baseline_id", "baseline_confidence", "candidates")} for row in rows]
    scores = score(inputs, device=device)
    p = np.zeros((len(rows), 9))
    for i, dist in enumerate(scores):
        if len(dist) != len(rows[i]["candidates"]) + 1 or abs(sum(dist) - 1.) > 1e-5:
            raise ValueError("Invalid exported distribution.")
        p[i, :len(dist)] = dist
    winner = p.argmax(1)
    right = np.array([bool(j and r["matched"] and r["candidates"][j - 1]["id"] in r["gold_ids"])
                      for j, r in zip(winner, rows, strict=True)])
    return p, right


def cutoff_result(rows, device):
    p, right = probabilities(rows, device)
    untag = np.array([r["gold_type"] == "untagged" for r in rows])
    return {label: select_cutoff(p, right, untag, target)[1] for label, target in (("primary", .70), ("conservative", .90))}


def freeze(device="cuda"):
    if LOCK.exists():
        verify_freeze()
        return
    selected = read(EXPORT / "decision.json")
    signature = selected["training_signature"]
    if selected["checkpoint_sha256"] != file_hash(EXPORT / "model.safetensors"):
        raise ValueError("Export differs from training.")
    if any(file_hash(ROOT / p) != digest for p, digest in signature["sources"].items()):
        raise ValueError("Source changed during training.")
    if any(file_hash(DEV / f"{s}.jsonl") != digest for s, digest in signature["inputs"].items()):
        raise ValueError("Development features changed during training.")
    with (DEV / "validation.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    check = cutoff_result(rows, device)
    for k in ("primary", "conservative"):
        for metric in ("threshold", "assigned", "correct", "untagged_correct"):
            if check[k][metric] != selected[k][metric]:
                raise ValueError(f"{k} {metric} differs from training export: {check[k][metric]} vs {selected[k][metric]}")
    v2_decision = read(UPSTREAM / "decision.json")
    v2_metrics = {s: v2_decision[s] for s in ("primary", "conservative")}
    v2_rows = ROOT / "data/v2-features/validation.jsonl"
    protected = newly_hit = displaced = changed = 0
    with v2_rows.open(encoding="utf-8") as source:
        for r, line in zip(rows, source, strict=True):
            old = json.loads(line)
            if (r["book"], r["spans"], r["matched"]) != (old["book"], old["spans"], old["matched"]):
                raise ValueError("Validation detections differ between frontends.")
            v2_ids = {c["id"] for c in old["candidates"]}
            v3_ids = {c["id"] for c in r["candidates"]}
            changed += v2_ids != v3_ids
            protected += bool(r["discourse"]["viewpoint_candidate"] in v3_ids - v2_ids)
            newly_hit += bool(r["gold_ids"] and not old["gold_ids"])
            displaced += bool(old["gold_ids"] and not r["gold_ids"])
    # Mask only learned numeric scene signals. Candidate sets, text and generated
    # evidence strings stay fixed, so this diagnostic isolates the numeric path.
    start = SIGNAL_NAMES.index(SCENE_SIGNALS[0])
    for r in rows:
        for c in r["candidates"]:
            c["signals"][start:start + len(SCENE_SIGNALS)] = [0.] * len(SCENE_SIGNALS)
    masked = cutoff_result(rows, device)
    save_json(OUT / "validation.json", dict(rows=len(rows), v2=v2_metrics, v3=check,
              numeric_scene_cues_zeroed_reselected_on_validation=masked, candidate_sets_changed=changed,
              protected_viewpoint_added=protected, gold_newly_in_candidates=newly_hit,
              gold_displaced_from_candidates=displaced, v2_validation_sha256=file_hash(v2_rows)))
    save_json(LOCK, dict(selection_data="PDNC validation", files=files(), protocol=read(ROOT / "v3/protocol.json"),
              primary=selected["primary"], conservative=selected["conservative"],
              checkpoint_sha256=selected["checkpoint_sha256"]))
    verify_freeze()
    print(f"Frozen {selected['checkpoint_sha256']} | threshold {selected['threshold']:.8f}")


if __name__ == "__main__":
    freeze()
