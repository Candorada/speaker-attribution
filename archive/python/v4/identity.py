"""Verify provisional owners against the chapter and earlier labeled encounters in the same book."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time

from v4.local_reader import DEFAULT_MODEL, _http, _model_id, _passage, _windows
from v4.study import jsonl


INSTRUCTIONS = """You are the second reader of a novel. Verify provisional utterance owners against the marked chapter. Reconstruct the scene first: viewpoint, possessed or impersonated bodies, addressees, collective shouts versus individual voices. Separate the mind that thinks a line from the subject it describes. A question and its response may have different owners. For each marked item supply the identified source, or null if the individual cannot be distinguished. Match a returning character to a distinctive earlier book identity when the text gives evidence of continuity. Use earlier encounters as leads, never as proof. Distinguish different people of the same rank. Name a chorus with its event or affiliation. A title such as a rank can be ambiguous: use a personal name if supported. When the evidence does not justify a correction keep the provisional name. Cite a short verbatim piece of current prose supporting each judgment. Supply only the requested JSON."""


def read(path):
    return [json.loads(x) for x in Path(path).read_bytes().splitlines()]


def words(s):
    return re.findall(r"[^\W\d_]{3,}",s.casefold())


def train_memory(train,out):
    cards=[]
    counts=Counter()
    docs=read(train)
    for d in docs:
        counts.update(set(words(d["text"])))
        raw=d["text"].encode()
        for r in d["refs"]:
            name=r["speaker"]
            if not name or r["kind"]!="speech":
                continue
            a,b=r["spans"][0][0],r["spans"][-1][1]
            around=raw[max(0,a-330):a].decode(errors="ignore")+" […] "+raw[b:b+130].decode(errors="ignore")
            cards.append(dict(name=name,chapter=d["chapter"],book=d["book"],context=" ".join(around.split())))
    n_chapters=len(docs)
    weight={w:math.log1p(n_chapters/(c+.5)) for w,c in counts.items()}
    out.write_text(json.dumps(dict(cards=cards,word_weights=weight,train_sha256=sha256(Path(train).read_bytes()).hexdigest()),
        ensure_ascii=False),encoding="utf-8")


def leads(prose,chapter,book,memory):
    weight=memory["word_weights"]
    query=Counter(words(prose))
    best={}
    for card in memory["cards"]:
        if card["book"]!=book or card["chapter"]>=chapter:
            continue
        terms=set(words(card["context"]+" "+card["name"]))
        norm=sum(weight.get(w,1)**2 for w in terms)**.5
        sim=sum(min(2,query[w])*weight.get(w,1)**2 for w in terms if w in query)/max(1,norm)
        age=chapter-card["chapter"]
        score=sim + 6/(age**.7)
        name=card["name"]
        if name not in best or score>best[name][0]:
            best[name]=(score,card)
    return [c for _,c in sorted(best.values(),key=lambda x:-x[0])[:12]]


def valid_name(name,text,history,leads_):
    if not name or len(name)>85 or len(name.split())>12:
        return False
    available={s.casefold() for s in [*history,*(c['name'] for c in leads_)]}
    if name.casefold() in available or name.casefold() in text.casefold():
        return True
    significant=set(words(name))-{"the","with","from","and","who","for","one"}
    return bool(significant) and significant<=set(words(text))


def verify(text,rows,chapter,book,memory,history=(),model=DEFAULT_MODEL):
    raw=text.encode()
    marked=[dict(i=i,spans=row["spans"]) for i,row in enumerate(rows,1)]
    result=[dict(r) for r in rows]
    for group in _windows(raw,marked,14000,18):
        scene=_passage(raw,group,14000)
        refs=leads(scene,chapter,book,memory)
        guesses=[(u["i"],rows[u["i"]-1]["kind"],rows[u["i"]-1]["speaker"]) for u in group]
        prompt=("Previous identities and circumstances within this book:\n" +
            "\n".join(f"{r['name']} — {r['context']}" for r in refs) +
            "\nOther recently inferred sources: "+json.dumps(history,ensure_ascii=False)+
            "\nCurrent marked chapter:\n"+scene+"\nProvisional (id,kind,owner): "+json.dumps(guesses,ensure_ascii=False))
        schema={"type":"object","properties":{"rows":{"type":"array","items":{"type":"object","properties":{
            "id":{"type":"integer"},"evidence":{"type":"string"},"owner":{"type":["string","null"]}},
            "required":["id","evidence","owner"]},"minItems":len(group),"maxItems":len(group)}},"required":["rows"]}
        res=_http("/api/chat",dict(model=model,think=False,stream=False,keep_alive="3m",format=schema,
            options=dict(seed=42,temperature=0,num_ctx=8192,num_predict=100*len(group)+80),
            messages=[dict(role="system",content=INSTRUCTIONS),dict(role="user",content=prompt)]))
        proposed=json.loads(res["message"]["content"]).get("rows",[]) if res.get("done_reason")!="length" else []
        for ip in group:
            i=ip["i"]
            matches=[p for p in proposed if p.get("id")==i]
            if len(matches)!=1:
                continue
            p=matches[0]
            evidence=" ".join(p.get("evidence","").split()).strip(' "“”')
            name=p.get("owner")
            if len(evidence)<4 or evidence.casefold() not in " ".join(scene.casefold().split()):
                continue
            if name is not None and not valid_name(name,text,history,refs):
                continue
            r=result[i-1]
            if r["kind"]!="system" and r["speaker"]!=name:
                r.update(speaker=name,confidence=.76 if name else .4,evidence="Second reading: "+evidence)
    return result


def apply(source,pred,output,memory_path,model):
    memory=json.loads(memory_path.read_bytes())
    docs=read(source); pred_rows=read(pred)
    start=time.monotonic(); result=[]; history=[]; last=None
    for d,p in zip(docs,pred_rows,strict=True):
        if (d["chapter"],d["source_sha256"])!=(p["chapter"],p["source_sha256"]):
            raise ValueError("Prediction/source mismatch")
        if last!=(d["book"],d["chapter"]-1):
            history=[]
        rows=verify(d["text"],p["rows"],d["chapter"],d["book"],memory,history,model)
        result.append(dict(book=d["book"],chapter=d["chapter"],source_sha256=d["source_sha256"],rows=rows))
        history=list(dict.fromkeys([*history,*(r["speaker"] for r in rows if r["speaker"])]))[-32:]
        last=(d["book"],d["chapter"])
        print(d["chapter"],round(time.monotonic()-start,1),flush=True)
    jsonl(output,result)
    output.with_suffix(".receipt.json").write_text(json.dumps(dict(model=model,local_model_manifest=_model_id(model),
        verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),memory_sha256=sha256(memory_path.read_bytes()).hexdigest(),
        seconds=time.monotonic()-start)),encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    subs=cli.add_subparsers(dest="action",required=True)
    fit=subs.add_parser("fit");fit.add_argument("train",type=Path);fit.add_argument("memory",type=Path)
    run=subs.add_parser("apply")
    for key in ("source","pred","output","memory"):
        run.add_argument(key,type=Path)
    run.add_argument("--model",default=DEFAULT_MODEL)
    args=cli.parse_args()
    if args.action=="fit":
        train_memory(args.train,args.memory)
    else:
        apply(args.source,args.pred,args.output,args.memory,args.model)
