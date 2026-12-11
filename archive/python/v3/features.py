"""Materialize only PDNC development splits. Labels join by byte spans after raw inference."""
import argparse
from collections import Counter
import json

from features import ROOT, file_hash, identity, key, name_index, save_json
from v3.frontend import analyze_book

DEV = ROOT / "artifacts/v3/features"


def prepare(split):
    if split not in ("train", "validation"):
        raise ValueError("This generator accepts PDNC development splits only.")
    source = ROOT / f"data/processed/{split}.jsonl"
    DEV.mkdir(parents=True, exist_ok=True)
    target = DEV / f"{split}.jsonl"
    temp = target.with_suffix(".tmp")
    manifest = json.loads((ROOT / "artifacts/manifest.json").read_text(encoding="utf-8"))
    expected = set(manifest["splits"][split])
    reports = {}
    with source.open(encoding="utf-8") as books, temp.open("w", encoding="utf-8", newline="\n") as out:
        for line in books:
            book = json.loads(line)
            name = book["book"]
            if name not in expected or name in reports:
                raise ValueError("Unexpected book or duplicate")
            quotes = analyze_book(book["text"], name)["quotes"]
            gold = {key(q["spans"]): q for q in book["quotes"]}
            if len(gold) != len(book["quotes"]):
                raise ValueError("Duplicate gold span group")
            names = name_index(book["characters"])
            stat = Counter(gold=len(gold), detected=len(quotes))
            for q in quotes:
                label = gold.pop(key(q["spans"]), None)
                matched = label is not None
                ids = [c["id"] for c in q["candidates"] if matched and identity(c, names) == label["speaker"]]
                stat["candidate_hits"] += bool(ids)
                stat["matched"] += matched
                q.update(book=name, matched=matched, gold_ids=ids, gold_type=label["type"] if matched else None)
                out.write(json.dumps(q, ensure_ascii=False, separators=(",", ":")) + "\n")
            reports[name] = dict(stat)
            print(f"{split} {name} | {stat['matched']} matched | {stat['candidate_hits']} candidate hits", flush=True)
    if set(reports) != expected:
        raise ValueError("Incomplete PDNC split")
    save_json(DEV / f"{split}-meta.json", {"books": reports, "source_sha256": file_hash(source),
              "features_sha256": file_hash(temp), "frontend_sha256": file_hash(ROOT / "v3/frontend.py")})
    temp.replace(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("splits", nargs="+", choices=("train", "validation"))
    for split in cli.parse_args().splits:
        prepare(split)
