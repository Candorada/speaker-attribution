"""Carry a previously grounded book role into an adjacent scene with corroborating prose."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from v4.roles import contents, resolve, tokens, vector
from v4.study import jsonl


NOMINAL=re.compile(r"\b(?:the|an?|one of the)\s+([A-Za-z][A-Za-z'-]*)\b",re.I)


def fit(train,casefile,out):
    evidence=json.loads(casefile.read_bytes())
    cards={(c["book"],c["chapter"],c["name"]):[] for c in evidence["cards"]}
    known=set()
    for d in contents(train):
        raw=d["text"].encode()
        for r in d["refs"]:
            key=(d["book"],d["chapter"],r["speaker"])
            if r["speaker"]:
                known.add(r["speaker"].casefold())
            if key not in cards:
                continue
            a,b=r["spans"][0][0],r["spans"][-1][1]
            around=(raw[max(0,a-1500):a]+b" "+raw[b:b+650]).decode(errors="ignore")
            cards[key].extend(m[1].casefold() for m in NOMINAL.finditer(around))
    for c in evidence["cards"]:
        c["nominals"]=sorted(set(cards[c["book"],c["chapter"],c["name"]]))
    evidence["known"]=sorted(known)
    out.write_text(json.dumps(evidence,ensure_ascii=False),encoding="utf-8")


def predict(text,rows,chapter,book,memory,previous=()):
    answer=resolve(text,rows,chapter,book,memory)
    recent={n for when,n in previous if 0<chapter-when<=3}
    roles={c["name"] for c in memory["cards"]}
    query=vector(Counter(tokens(text)),memory["weights"])
    scenes={}
    definite={m[1].casefold() for m in NOMINAL.finditer(text)}
    for r in answer:
        word=(r.get("speaker") or "").casefold()
        if r["kind"]!="speech" or word not in definite or word in memory["known"]:
            continue
        scores={}
        for card in memory["cards"]:
            age=chapter-card["chapter"]
            if card["book"]!=book or not 1<=age<=8 or word not in card["nominals"]:
                continue
            key=f"{book}:{card['chapter']}"
            if key not in scenes:
                doc=vector(memory["scenes"][key],memory["weights"])
                scenes[key]=sum(x*doc.get(w,0) for w,x in query.items())
            score=scenes[key]/math.sqrt(1+.16*(age-1))
            if score<.13:
                continue
            name=card["name"]
            if name in recent:
                score+=.09
            scores[name]=max(score,scores.get(name,0))
        order=sorted(scores,key=scores.get,reverse=True)
        if order and order[0] in recent and (len(order)==1 or scores[order[0]]-scores[order[1]]>=.065):
            r.update(speaker=order[0],evidence="Previously identified role with supporting scene continuity and repeated description.")
    updated=[[when,n] for when,n in previous if chapter-when<3]
    updated.extend([chapter,n] for n in sorted({r["speaker"] for r in answer if r.get("speaker") in roles}))
    return answer,updated


def run(sources,predictions,mem,out):
    memory=json.loads(mem.read_bytes());previous=[];last=None;result=[]
    for d,p in zip(contents(sources),contents(predictions),strict=True):
        if (d["chapter"],d["source_sha256"])!=(p["chapter"],p["source_sha256"]):
            raise ValueError("Source mismatch")
        if last!=(d["book"],d["chapter"]-1):
            previous=[]
        rows,previous=predict(d["text"],p["rows"],d["chapter"],d["book"],memory,previous)
        result.append(dict(p,rows=rows));last=d["book"],d["chapter"]
    jsonl(out,result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);subs=cli.add_subparsers(dest="action",required=True)
    for cmd,fields in (("fit",("train","casefile","out")),("apply",("sources","predictions","mem","out"))):
        sub=subs.add_parser(cmd)
        for f in fields:sub.add_argument(f,type=Path)
    a=cli.parse_args()
    fit(a.train,a.casefile,a.out) if a.action=="fit" else run(a.sources,a.predictions,a.mem,a.out)
