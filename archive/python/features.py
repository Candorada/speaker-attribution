"""Extract raw-text predictions first, then join PDNC annotations for supervision/scoring."""
import argparse
from collections import Counter, defaultdict, deque
from itertools import combinations
import hashlib
import json
from pathlib import Path
import unicodedata

from frontend import analyze_book

ROOT = Path(__file__).resolve().parent
FEATURES = ROOT / "data/features"


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def key(spans):
    return tuple(tuple(pair) for pair in spans)


def normalized(name):
    return " ".join(unicodedata.normalize("NFC", name).casefold().replace("’", "'").split())


def surfaces(person):
    return {normalized(s) for s in [person["name"], *person.get("aliases", [])] if s}


def name_index(characters):
    index = defaultdict(set)
    for who, names in characters.items():
        for name in names:
            index[normalized(name)].add(who)
    return index


def identity(person, index):
    hits = [index[n] for n in surfaces(person) if n in index]
    compatible = set.intersection(*hits) if hits else set()
    return next(iter(compatible)) if len(compatible) == 1 else None


def audit_cast(cast, index):
    counts = Counter()
    ids_by_gold = Counter()
    for person in cast:
        who = identity(person, index)
        if who is not None:
            ids_by_gold[who] += 1
        for a, b in combinations(sorted(surfaces(person)), 2):
            left, right = index.get(a, set()), index.get(b, set())
            if left and right and not left.intersection(right):
                counts["false"] += 1
            elif len(left) == len(right) == 1 and left == right:
                counts["confirmed"] += 1
            else:
                counts["unresolved"] += 1
    counts["gold_people_with_multiple_inferred_ids"] = sum(n > 1 for n in ids_by_gold.values())
    return counts


def prepare(split):
    if split == "test":
        from evaluate import verify_freeze
        verify_freeze()
    FEATURES.mkdir(parents=True, exist_ok=True)
    output = FEATURES / f"{split}.jsonl"
    temp = output.with_suffix(".tmp")
    source = ROOT / "data/processed" / f"{split}.jsonl"
    meta = {"books": {}, "processed_sha256": file_hash(source),
            "frontend_sha256": file_hash(ROOT / "frontend.py"),
            "features_script_sha256": file_hash(__file__)}
    with source.open(encoding="utf-8") as books, temp.open("w", encoding="utf-8", newline="\n") as rows:
        for line in books:
            book = json.loads(line)
            # Only these two inputs reach the deployed detector, cast builder and baseline.
            raw = analyze_book(book["text"], book["book"])
            index = name_index(book["characters"])
            annotations = defaultdict(deque)
            for label in book["quotes"]:
                annotations[key(label["spans"])].append(label)
            gold_parts = Counter(s for q in book["quotes"] for s in key(q["spans"]))
            pred_parts = Counter(s for q in raw["quotes"] for s in key(q["spans"]))
            stat = {"gold": len(book["quotes"]), "detected": len(raw["quotes"]),
                    "matched": 0, "gold_types": dict(Counter(q["type"] for q in book["quotes"])),
                    "gold_components": gold_parts.total(), "detected_components": pred_parts.total(),
                    "matched_components": (gold_parts & pred_parts).total(),
                    "gold_interrupted": sum(len(q["spans"]) > 1 for q in book["quotes"]),
                    "matched_interrupted": 0, "with_gold_addressee_negative": 0,
                    "cast_size": len(raw["cast"]), "alias_pairs": dict(audit_cast(raw["cast"], index)),
                    "suggestions": len(raw.get("proposed_aliases", []))}
            for q in raw["quotes"]:
                same = annotations.get(key(q["spans"]))
                label = same.popleft() if same else None
                gold_ids = []
                if label is not None:
                    stat["matched"] += 1
                    stat["matched_interrupted"] += len(label["spans"]) > 1
                    mapping = {c["id"]: identity(c, index) for c in q["candidates"]}
                    gold_ids = [cid for cid, who in mapping.items() if who == label["speaker"]]
                    addressees = set(label.get("addressees", [])) - {label["speaker"]}
                    stat["with_gold_addressee_negative"] += bool(addressees.intersection(mapping.values()))
                row = {k: q[k] for k in ("spans", "candidates", "context", "baseline_id",
                                         "baseline_confidence")}
                row.update(book=book["book"], matched=label is not None, gold_ids=gold_ids,
                           gold_type=label["type"] if label is not None else None)
                rows.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            meta["books"][book["book"]] = stat
            print(f"{split} {book['book']}: {stat['matched']}/{stat['gold']} exact groups", flush=True)
    meta["feature_sha256"] = file_hash(temp)
    save_json(FEATURES / f"{split}-meta.json", meta)
    temp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=["train", "validation", "test"])
    for part in parser.parse_args().splits:
        prepare(part)
