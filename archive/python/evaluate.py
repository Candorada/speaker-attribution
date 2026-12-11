"""Freeze validation choices or score the frozen end-to-end systems."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from features import ROOT, FEATURES, file_hash, save_json

ART = ROOT / "artifacts"
MODEL = ART / "model"
FROZEN = ART / "frozen.json"


def frozen_inputs():
    paths = [ROOT / f for f in ("frontend.py", "ranker.py", "features.py", "evaluate.py",
                                 "train_ranker.py", "fetch_minibert.py", "prepare_pdnc.py",
                                 "artifacts/manifest.json")]
    paths += [FEATURES / f"{s}-meta.json" for s in ("train", "validation")]
    paths += sorted(p for p in MODEL.iterdir() if p.is_file())
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths}


def freeze():
    for required in ("model.safetensors", "decision.json", "config.json", "vocab.txt"):
        if not (MODEL / required).is_file():
            raise RuntimeError(f"Missing selected model artifact {required}")
    decision = json.loads((MODEL / "decision.json").read_text(encoding="utf-8"))
    if decision["checkpoint_sha256"] != file_hash(MODEL / "model.safetensors"):
        raise RuntimeError("Selected weights differ from training export")
    for split in ("train", "validation"):
        meta = json.loads((FEATURES / f"{split}-meta.json").read_text(encoding="utf-8"))
        if decision["training_signature"][f"{split}_sha256"] != meta["feature_sha256"]:
            raise RuntimeError(f"{split} inputs differ from the selected training run")
        for field, path in [("frontend_sha256", ROOT / "frontend.py"),
                            ("feature_sha256", FEATURES / f"{split}.jsonl"),
                            ("features_script_sha256", ROOT / "features.py")]:
            if meta[field] != file_hash(path):
                raise RuntimeError(f"{split} inputs changed after preparation: {path}")
    record = {"files": frozen_inputs(), "selected_on": "PDNC validation",
              "decision": decision}
    if FROZEN.exists():
        verify_freeze()
        return
    save_json(FROZEN, record)


def verify_freeze():
    if not FROZEN.exists():
        raise RuntimeError("Run evaluate.py freeze after validation selection.")
    if frozen_inputs() != json.loads(FROZEN.read_text(encoding="utf-8"))["files"]:
        raise RuntimeError("Frozen experiment inputs differ. See artifacts/frozen.json.")


def ratio(n, d):
    return n / d if d else None


def account(rows, predictions, books):
    if len(predictions) != len(rows):
        raise ValueError("Prediction count differs from detected quotation count")
    gold_types = Counter()
    aliases = Counter({"confirmed": 0, "false": 0, "unresolved": 0,
                       "gold_people_with_multiple_inferred_ids": 0})
    extra = Counter()
    for b in books.values():
        gold_types.update(b["gold_types"])
        aliases.update(b["alias_pairs"])
        extra.update({k: b[k] for k in ("matched_components", "detected_components", "gold_components",
                                        "matched_interrupted", "gold_interrupted", "with_gold_addressee_negative")})
    gold = sum(gold_types.values())
    n = len(rows)
    matched = sum(r["matched"] for r in rows)
    has_id = sum(bool(r["gold_ids"]) for r in rows)
    assigned = correct = assigned_unmatched = 0
    by_type = {t: Counter() for t in gold_types}
    for r, (who, confidence) in zip(rows, predictions, strict=True):
        if not (0 <= confidence <= 1):
            raise ValueError("Invalid decision confidence")
        if who is not None and who not in {c["id"] for c in r["candidates"]}:
            raise ValueError("Assigned ID is absent from candidate set")
        assigned += who is not None
        right = who is not None and who in r["gold_ids"]
        correct += right
        assigned_unmatched += who is not None and not r["matched"]
        if r["matched"]:
            group = by_type[r["gold_type"]]
            group["correct"] += right
            group["matched"] += 1
            group["assigned"] += who is not None
            group["candidate_hit"] += bool(r["gold_ids"])
    return {
        "gold": gold, "detected": n, "exact_matches": matched, "assigned": assigned,
        "correct": correct, "wrong": assigned - correct, "assigned_unmatched": assigned_unmatched,
        "detection_precision": ratio(matched, n), "detection_recall": ratio(matched, gold),
        "component_counts": dict(extra),
        "component_precision": ratio(extra["matched_components"], extra["detected_components"]),
        "component_recall": ratio(extra["matched_components"], extra["gold_components"]),
        "interrupted_group_recall": ratio(extra["matched_interrupted"], extra["gold_interrupted"]),
        "candidate_hits": has_id, "candidate_recall_on_matches": ratio(has_id, matched),
        "candidate_recall_all_gold": ratio(has_id, gold),
        "coverage_among_detections": ratio(assigned, n), "assigned_precision": ratio(correct, assigned),
        "wrong_per_100_assigned": ratio(100 * (assigned-correct), assigned),
        "accuracy_all_gold": ratio(correct, gold), "accuracy_on_exact_matches": ratio(correct, matched),
        "types": {t: {**v, "gold": gold_types[t],
                      "accuracy_all_gold": ratio(v["correct"], gold_types[t]),
                      "accuracy_on_matches": ratio(v["correct"], v["matched"]),
                      "accuracy_when_assigned_and_matched": ratio(v["correct"], v["assigned"])}
                  for t, v in by_type.items()},
        "alias_pairs": dict(aliases),
        "proposed_alias_links": sum(b["suggestions"] for b in books.values()),
        "cast_entries": sum(b["cast_size"] for b in books.values()),
    }


def score(split, device):
    from ranker import predict
    verify_freeze()
    meta = json.loads((FEATURES / f"{split}-meta.json").read_text(encoding="utf-8"))
    inputs = FEATURES / f"{split}.jsonl"
    if (meta["feature_sha256"] != file_hash(inputs) or
        meta["frontend_sha256"] != file_hash(ROOT / "frontend.py") or
        meta["features_script_sha256"] != file_hash(ROOT / "features.py")):
        raise RuntimeError("Feature provenance mismatch")
    with inputs.open(encoding="utf-8") as reader:
        rows = [json.loads(line) for line in reader]
    blind = [{k: row[k] for k in ("context", "candidates", "baseline_id", "baseline_confidence")}
             for row in rows]
    start = time.perf_counter()
    pred = predict(blind, MODEL, device=device)
    elapsed = time.perf_counter() - start
    base = [(r["baseline_id"], r["baseline_confidence"]) for r in rows]
    results = {"split": split, "freeze_sha256": file_hash(FROZEN), "ranker_seconds": elapsed,
               "baseline": account(rows, base, meta["books"]), "trained": account(rows, pred, meta["books"]),
               "books": {}}
    for book, summary in meta["books"].items():
        which = [i for i, row in enumerate(rows) if row["book"] == book]
        subset = [rows[i] for i in which]
        results["books"][book] = {k: account(subset, [p[i] for i in which], {book: summary})
                                  for k, p in [("baseline", base), ("trained", pred)]}
    save_json(ART / f"{split}-evaluation.json", results)
    for method in ("baseline", "trained"):
        print(method, json.dumps({k: v for k, v in results[method].items() if k != "types"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "validation", "test"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    freeze() if args.action == "freeze" else score(args.action, args.device)
