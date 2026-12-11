"""Join v2 raw-text predictions to labels only after the chapter frontend has run."""
import argparse
from collections import Counter
import json
from pathlib import Path

from features import ROOT, audit_cast, file_hash, identity, key, name_index, save_json
from v2.frontend import analyze_book


FEATURES = ROOT / "data/v2-features"


def prepare(split):
    if split == "test":
        from v2.benchmark import verify_freeze
        verify_freeze()
    FEATURES.mkdir(parents=True, exist_ok=True)
    target = FEATURES / f"{split}.jsonl"
    temp = target.with_suffix(".tmp")
    source = ROOT / "data/processed" / f"{split}.jsonl"
    meta = {"books": {}, "processed_sha256": file_hash(source),
            "frontend_sha256": file_hash(ROOT / "v2/frontend.py"),
            "upstream_frontend_sha256": file_hash(ROOT / "frontend.py"),
            "features_script_sha256": file_hash(__file__)}
    with source.open(encoding="utf-8") as books, temp.open("w",encoding="utf-8",newline="\n") as out:
        for line in books:
            book = json.loads(line)
            inferred = analyze_book(book["text"],book["book"])
            gold = {key(q["spans"]):q for q in book["quotes"]}
            if len(gold)!=len(book["quotes"]):
                raise ValueError(f"{book['book']}: duplicate annotated span group")
            index = name_index(book["characters"])
            true_parts = Counter(part for spans in gold for part in spans)
            pred_parts = Counter(part for q in inferred["quotes"] for part in key(q["spans"]))
            stat = {"gold":len(gold),"detected":len(inferred["quotes"]),"matched":0,
                    "candidate_hits":0,"gold_types":dict(Counter(q["type"] for q in gold.values())),
                    "gold_components":true_parts.total(),"detected_components":pred_parts.total(),
                    "matched_components":(true_parts & pred_parts).total(),
                    "gold_interrupted":sum(len(s)>1 for s in gold),"matched_interrupted":0,
                    "with_gold_addressee_negative":0,"cast_size":len(inferred["cast"]),
                    "alias_pairs":dict(audit_cast(inferred["cast"],index)),
                    "suggestions":len(inferred["proposed_aliases"])}
            for q in inferred["quotes"]:
                label = gold.pop(key(q["spans"]),None)
                ids = []
                if label is not None:
                    mapping = {c["id"]:identity(c,index) for c in q["candidates"]}
                    ids = [cid for cid, who in mapping.items() if who == label["speaker"]]
                    stat["candidate_hits"] += bool(ids)
                    stat["matched"] += 1
                    stat["matched_interrupted"] += len(label["spans"])>1
                    addressees = set(label.get("addressees",[]))-{label["speaker"]}
                    stat["with_gold_addressee_negative"] += bool(addressees.intersection(mapping.values()))
                q.update(book=book["book"],matched=label is not None,gold_ids=ids,
                         gold_type=label["type"] if label is not None else None)
                out.write(json.dumps(q,ensure_ascii=False,separators=(",",":"))+"\n")
            meta["books"][book["book"]] = stat
            print(f"{split} {book['book']}: {stat['matched']} matched, {stat['candidate_hits']} candidate hits",flush=True)
    meta["feature_sha256"] = file_hash(temp)
    save_json(FEATURES / f"{split}-meta.json",meta)
    temp.replace(target)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits",nargs="+",choices=["train","validation","test"])
    for split in parser.parse_args().splits:
        prepare(split)
