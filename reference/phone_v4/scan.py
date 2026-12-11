"""Scan raw English chapters with the Phone v4 speaker and voice pipeline."""
import argparse
import json
from pathlib import Path
import re

from reference.scan import DEFAULT_WEIGHTS, Detector
from reference.voice.chapter_v4 import apply_chapter_voice
from .score import SpeakerRanker
from .discourse import adjust

def prepare_rows(text, base):
    raw = text.encode()
    result = []
    cast = [p["name"] for p in base["cast"]]
    for i, q in enumerate(base["quotes"]):
        if q["kind"] != "speech":
            continue
        a,b = q["spans"][0][0],q["spans"][-1][1]
        left=raw[max(0,a-2400):a].decode(errors="ignore")
        right=raw[b:b+1800].decode(errors="ignore")
        near=(left[-550:]+" "+right[:270]).casefold()
        ranked=sorted((c for c in q["candidates"] if c.get("name")),key=lambda c:-c["probability"])
        extra=[p for p in cast if re.search(r"\b"+re.escape(p.casefold())+r"\b",near)]
        names=list(dict.fromkeys([c["name"] for c in ranked[:5]]+extra+[c["name"] for c in ranked[5:]]))[:12]
        result.append((i,dict(quote=" ".join(raw[x:y].decode() for x,y in q["spans"]),context_before=left,context_after=right,candidates=names)))
    return result

def combine(base, indices, scores, weight, protect):
    output = dict(base,quotes=base["quotes"].copy())
    people = {p["name"]:p["id"] for p in base["cast"]}
    for i,s in zip(indices,scores,strict=True):
        q = base["quotes"][i]
        if q.get("confidence_basis")=="explicit-tag" or q["confidence"]>=protect:
            continue
        old = {c.get("name"):c["probability"] for c in q["candidates"]}
        learned = {c["name"]:c["probability"] for c in s["candidates"]}
        # An arithmetic mixture allows a strong new reading to recover a low-prior candidate.
        probabilities={n:(1-weight)*old.get(n,0.)+weight*learned.get(n,0.) for n in dict.fromkeys([*learned,*old])}
        best=max(probabilities,key=probabilities.get)
        output["quotes"][i]=dict(q,speaker_label=best,speaker_id=people.get(best),status="assigned" if best else "unknown",confidence=probabilities[best],unknown_probability=probabilities.get(None,0.),confidence_basis="phone-v4-mixture",candidates=[dict(name=n,id=people.get(n),probability=p) for n,p in probabilities.items()])
    return output


class DetectorV4:
    def __init__(self, resources, base_weights=DEFAULT_WEIGHTS, library=None, device="cpu", backend="pytorch"):
        resources = Path(resources)
        self.selection = json.loads((resources / "selection.json").read_bytes())
        self.base = Detector(base_weights, library, device)
        self.ranker = SpeakerRanker(resources, backend, device)

    def scan(self, source, book, chapter, previous=None):
        doc, base = self.base.scan_speakers(source, book, chapter, previous)
        cfg = self.selection
        rows = [(i, row) for i, row in prepare_rows(doc["text"], base)
                if base["quotes"][i]["confidence"] < cfg["protect"]
                and base["quotes"][i].get("confidence_basis") != "explicit-tag"]
        scores = self.ranker.score([row for _, row in rows])
        result = combine(base, [i for i, _ in rows], scores, cfg["weight"], cfg["protect"])
        result = adjust(result, doc["text"], cfg["beat"])
        return apply_chapter_voice(doc, result, previous["voice_state"] if previous else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--resources", required=True, type=Path, help="Extracted v4 ranker directory")
    cli.add_argument("--base-weights", default=DEFAULT_WEIGHTS, type=Path)
    cli.add_argument("--library", type=Path, help="Optional path to the v3 native library")
    cli.add_argument("--book", required=True)
    cli.add_argument("--chapter", required=True, type=int)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--backend", choices=["pytorch", "onnx"], default="pytorch")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = cli.parse_args()
    engine = DetectorV4(args.resources, args.base_weights, args.library, args.device, args.backend)
    history = json.loads(args.previous.read_bytes()) if args.previous else None
    output = engine.scan(args.source.read_bytes(), args.book, args.chapter, history)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
