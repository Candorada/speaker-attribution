"""Use the fitted typography profile with generated owners and compact viewpoint predictions."""
import argparse
import json
from pathlib import Path

from v4.explicit import apply as explicit
from v4.extract import units
from v4.fusion import combine
from v4.role_continuity import predict
from v4.roles import contents
from v4.study import jsonl


def typed(text,rows,profile):
    proposed={tuple(map(tuple,r["spans"])):r for r in rows}
    out=[]
    for u in units(text):
        key=tuple(map(tuple,u["spans"]))
        row=proposed.get(key)
        kind=profile["preferred_kind"].get(u["style"])
        if not row and not kind:
            continue
        r=dict(row) if row else dict(spans=u["spans"],speaker=None,kind=kind,confidence=0.)
        if kind in ("thought","system"):
            r["kind"]=kind
        elif kind is None and r["kind"]=="thought" and u["style"]=="double":
            # The separate thought convention is reliable; a double quote can also be a system message.
            if profile["preferred_kind"].get("single")=="thought":r["kind"]="speech"
        default=profile["system_source"].get(u["style"])
        if r["kind"]=="system" and default:
            r.update(speaker=default,confidence=.96,confidence_basis="Training-set issuer regularity for this format.")
        out.append(r)
    return out


def run(sources,base,student,profile_path,memory_path,out):
    prof=json.loads(profile_path.read_bytes());mem=json.loads(memory_path.read_bytes())
    state=[];last=None;result=[]
    for d,p,s in zip(contents(sources),contents(base),contents(student),strict=True):
        if len({(z["chapter"],z["source_sha256"]) for z in (d,p,s)})!=1:raise ValueError("Source mismatch")
        n,b=d["chapter"],d["book"]
        if last!=(b,n-1):state=[]
        rows=combine(typed(d["text"],p["rows"],prof),s["rows"])
        rows,state=predict(d["text"],rows,n,b,mem,state)
        rows=explicit(d["text"],rows)
        result.append(dict(p,rows=rows));last=b,n
    jsonl(out,result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("sources","base","student","profile","memory","output"):cli.add_argument(name,type=Path)
    a=cli.parse_args();run(a.sources,a.base,a.student,a.profile,a.memory,a.output)
