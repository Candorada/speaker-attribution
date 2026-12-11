"""Use the supervised viewpoint classifier on thoughts it recognizes confidently."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from v4.study import jsonl


THOUGHT_THRESHOLD = .90


def combine(rows,student_rows):
    compact={tuple(map(tuple,r["spans"])):r for r in student_rows}
    out=[]
    for row in rows:
        chosen=dict(row)
        other=compact.get(tuple(map(tuple,row["spans"])))
        if (row["kind"]=="thought" and other and other["kind"]=="thought" and
                other["speaker"] and other["confidence"]>=THOUGHT_THRESHOLD):
            chosen.update(speaker=other["speaker"],confidence=other["confidence"],
                          confidence_basis="Uncalibrated compact ranker score for the viewpoint character.",
                          evidence="Supervised viewpoint classifier",
                          candidates=other.get("candidates",[]))
        out.append(chosen)
    return out


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def run(reader,student,output):
    results=[]
    for x,y in zip(reader.read_bytes().splitlines(),student.read_bytes().splitlines(),strict=True):
        x,y=json.loads(x),json.loads(y)
        if (x["chapter"],x["source_sha256"])!=(y["chapter"],y["source_sha256"]):
            raise ValueError("Chapter order or source text mismatch")
        results.append(dict(x,rows=combine(x["rows"],y["rows"])))
    jsonl(output,results)
    receipt={"model":"chapter reader with supervised viewpoint ranking","threshold":THOUGHT_THRESHOLD,
             "fusion_reader_sha256":file_hash(Path(__file__)),
             "reader_predictions":file_hash(reader),"student_predictions":file_hash(student)}
    for tag,p in (("primary",reader),("student",student)):
        side=p.with_suffix(".receipt.json")
        if side.exists():
            rec=json.loads(side.read_bytes())
            for name in ("local_model_manifest","profile_sha256","reader_sha256","extractor_sha256","weights_sha256"):
                if name in rec:
                    receipt[tag+"_"+name]=rec[name]
    output.with_suffix(".receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("reader","student","output"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    run(args.reader,args.student,args.output)
