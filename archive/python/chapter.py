"""Attribute a UTF-8 chapter to inferred book characters, entirely on this PC."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import frontend


def save(path, payload):
    data = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if path is None:
        sys.stdout.buffer.write(data)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temporary:
            temporary.write(data)
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", type=Path, help="Chapter file, encoded as UTF-8 with original line endings.")
    parser.add_argument("--book", required=True, help="A stable book key. Reuse it for each chapter.")
    parser.add_argument("--state-in", type=Path, help="State saved after the preceding chapter in this book.")
    parser.add_argument("--state-out", type=Path, help="Save cumulative cast state for the next chapter.")
    parser.add_argument("--output", "-o", type=Path, help="Write UTF-8 JSON here (default: standard output).")
    parser.add_argument("--method", choices=("model","baseline"), default="model")
    parser.add_argument("--model-dir", type=Path, help="Select an exported checkpoint. Defaults to the latest available v3, v2 or v1 model.")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = parser.parse_args()
    inputs = {args.chapter.resolve()}
    if args.state_in:
        inputs.add(args.state_in.resolve())
    if args.output and args.output.resolve() in inputs:
        parser.error("The result would overwrite an input file. Choose a separate output path.")
    if args.state_out and args.state_out.resolve() in {args.chapter.resolve(), args.output and args.output.resolve()}:
        parser.error("Choose a state output path distinct from the chapter and the result.")

    raw = args.chapter.read_bytes()
    text = raw.decode("utf-8")   # UTF-8 BOM, CRLF and combining marks retain their original byte lengths.
    state = json.loads(args.state_in.read_text(encoding="utf-8")) if args.state_in else None
    architecture = None
    if args.method == "model":
        artifacts = Path(__file__).resolve().parent / "artifacts"
        model_dir = args.model_dir or next((p for p in (artifacts / "v3/model", artifacts / "v2/model")
                                           if (p / "decision.json").is_file()), artifacts / "model")
        architecture = json.loads((model_dir / "config.json").read_bytes())["architecture"]
        if architecture == "PerspectiveRanker":
            from v2.model import classify
            from v3.frontend import analyze
            from v3.infer import score
            analysis = analyze(text, args.book, state)
            rows = analysis["quotes"]
            threshold = json.loads((model_dir / "decision.json").read_bytes())["threshold"]
            probabilities = score(rows, device=args.device, model_dir=model_dir)
            assignments = [classify(row, probs, threshold) for row, probs in zip(rows, probabilities, strict=True)]
        elif architecture == "MentionRanker":
            from v2 import frontend as v2_frontend, model as v2_model
            analysis = v2_frontend.analyze(text,args.book,state)
            assignments = v2_model.predict(analysis["quotes"], model_dir=model_dir, device=args.device)
        elif architecture == "SpeakerRanker":
            from ranker import predict
            analysis = frontend.analyze(text,args.book,state)
            assignments = predict(analysis["quotes"],model_dir,args.device)
        else:
            parser.error(f"Unsupported model architecture: {architecture}")
        confidence_kind = "softmax probability of returned class, including learned unknown on abstention"
    else:
        analysis = frontend.analyze(text,args.book,state)
        assignments = [(q["baseline_id"],q["baseline_confidence"]) for q in analysis["quotes"]]
        confidence_kind = "rule score for character assignment (0 when no rule assigned a character)"
    quotes = []
    for quote,(pid,confidence) in zip(analysis["quotes"],assignments,strict=True):
        spans = quote["spans"]
        quotes.append({
            "spans": spans, "segments":[raw[s:e].decode("utf-8") for s,e in spans],
            "kind":quote["kind"], "speaker_id":pid,
            "status":"assigned" if pid else "unknown", "confidence":confidence,
            "candidate_ids":[c["id"] for c in quote["candidates"]],
        })
    result = {
        "schema_version":1, "book":args.book, "input_sha256":hashlib.sha256(raw).hexdigest(),
        "span_unit":"UTF-8 bytes, zero-based half-open offsets, excluding quotation delimiters",
        "method":args.method, "confidence_kind":confidence_kind, "quotes":quotes,
        "cast":analysis["cast"], "proposed_aliases":analysis["proposed_aliases"],
    }
    if architecture is not None:
        result["architecture"] = architecture
        result["checkpoint_sha256"] = json.loads((model_dir / "decision.json").read_bytes())["checkpoint_sha256"]
    save(args.output,result)
    if args.state_out:
        save(args.state_out,analysis["state"])


if __name__ == "__main__":
    main()
