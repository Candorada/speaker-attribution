"""Withhold an owner when the chapter reader and compact ranker disagree."""
from v4.eval_metrics import norm


def selective(reader_rows,student_rows,cutoffs):
    compact={tuple(map(tuple,r["spans"])):r for r in student_rows}
    out=[]
    for r in reader_rows:
        row=dict(r)
        student=compact.get(tuple(map(tuple,r["spans"])))
        agreed=bool(student and student["kind"]==r["kind"] and r.get("speaker") and
            norm(student["speaker"])==norm(r["speaker"]) and r["confidence"]>=cutoffs[0] and
            student["confidence"]>=cutoffs[1])
        if row.get("speaker") and not agreed:
            row.update(speaker=None,confidence_basis="Provisional reader score. The consensus rule withheld the name.")
        elif agreed:
            row["confidence_basis"]="Both models agreed. The value is the chapter reader's original evidence score."
        out.append(row)
    return out
