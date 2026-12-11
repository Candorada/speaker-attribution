"""Ground short role descriptions in earlier annotated scenes from the same book."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from v4.study import jsonl


WORDS=re.compile(r"[^\W\d_]+")
COLLECTIVES={"crowd","audience","spectators","mob","chorus"}
EVENTS=("tournament","trial","auction","concert","festival","rally","wedding","assembly","ceremony","parade")


def tokens(text):
    return [w for w in WORDS.findall(text.casefold()) if len(w)>2]


def contents(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def fit(path,dest):
    docs=contents(path)
    df=Counter()
    cards=[]
    scenes={}
    for d in docs:
        counts=Counter(tokens(d["text"]))
        df.update(counts.keys())
        raw=d["text"].encode()
        scenes[f"{d['book']}:{d['chapter']}"]=counts
        for r in d["refs"]:
            name=r["speaker"]
            if not name or len(name.split())<2 or r["kind"]!="speech":
                continue
            # Descriptive roles contain a common noun. Fully title-cased personal names
            # and honorifics stay under the reader's separate name-grounding procedure.
            if not any(w.islower() and len(w)>2 and w not in {"the","with","and","for","from","who"} for w in name.split()):
                continue
            a,b=r["spans"][0][0],r["spans"][-1][1]
            close=raw[max(0,a-290):a].decode(errors="ignore")+" "+raw[b:b+80].decode(errors="ignore")
            cards.append(dict(book=d["book"],chapter=d["chapter"],name=name,near=sorted(set(tokens(close)))))
    weights={w:math.log((1+len(docs))/(1+n))+.25 for w,n in df.items()}
    # Each prototype is a topic vector plus the words observed near the identified source.
    dest.write_text(json.dumps(dict(cards=cards,scenes=scenes,weights=weights),ensure_ascii=False),encoding="utf-8")


def vector(counter,weights):
    result={w:math.log1p(c)*weights[w] for w,c in counter.items() if w in weights}
    length=math.sqrt(sum(v*v for v in result.values())) or 1
    return {w:x/length for w,x in result.items()}


def resolve(text,rows,chapter,book,memory):
    counts=Counter(tokens(text))
    weights=memory["weights"]
    query=vector(counts,weights)
    scenes={}
    relevant=[]
    for card in memory["cards"]:
        age=chapter-card["chapter"]
        if card["book"]!=book or not 1<=age<=8:
            continue
        key=f"{book}:{card['chapter']}"
        if key not in scenes:
            doc=vector(memory["scenes"][key],weights)
            scenes[key]=sum(x*doc.get(w,0) for w,x in query.items())
        relevant.append((card,scenes[key],age))
    events=[e for e in EVENTS if counts[e]>0]
    answer=[]
    for row in rows:
        r=dict(row)
        name=r.get("speaker") or ""
        if r["kind"]=="speech" and name:
            source_key=re.sub(r"^(the|an?|one) +","",name.casefold())
            if source_key in COLLECTIVES and events:
                # Rank event descriptions by proximity to the collective's own mentions.
                positions=[m.start() for m in re.finditer(r"\b"+re.escape(source_key)+r"\b",text,re.I)]
                distance={e:min((abs(m.start()-p) for m in re.finditer(r"\b"+e+r"\b",text,re.I)
                                for p in positions),default=len(text)) for e in events}
                ordered_events=sorted(events,key=distance.get)
                # The event word and collective are both explicit in this chapter.
                if len(events)==1 or distance[ordered_events[0]]*2<distance[ordered_events[1]]:
                    r["speaker"]=ordered_events[0].capitalize()+" "+source_key
                    r["evidence"]="Collective identified by the event named in the chapter."
            elif len(source_key.split())<=2 and re.search(r"\b(?:an?|the|one of the)\s+"+re.escape(source_key)+r"\b",text,re.I):
                source=set(tokens(source_key))
                choices={}
                for card,sim,age in relevant:
                    n=card["name"]
                    if not source or not source.issubset(set(card["near"])|set(tokens(n))):
                        continue
                    if set(tokens(n))<=source or name.casefold()==n.casefold():
                        continue
                    score=sim/math.sqrt(1+(age-1)*.16)
                    choices[n]=max(choices.get(n,0),score)
                ordered=sorted(choices.items(),key=lambda x:-x[1])
                if ordered:
                    winner,strength=ordered[0]
                    runner=ordered[1][1] if len(ordered)>1 else 0
                    # Require positive scene continuity and separation from alternate identities.
                    if strength>=.18 and strength-runner>=.045:
                        r.update(speaker=winner,evidence="Previous named role, matching source wording and scene context.")
        answer.append(r)
    return answer


def apply(source,pred,out,memory):
    mem=json.loads(memory.read_bytes())
    docs=contents(source);results=[]
    for d,p in zip(docs,contents(pred),strict=True):
        if (d["chapter"],d["source_sha256"])!=(p["chapter"],p["source_sha256"]):
            raise ValueError("Source mismatch")
        results.append(dict(p,rows=resolve(d["text"],p["rows"],d["chapter"],d["book"],mem)))
    jsonl(out,results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    subs=cli.add_subparsers(dest="action",required=True)
    train=subs.add_parser("fit");train.add_argument("train",type=Path);train.add_argument("memory",type=Path)
    infer=subs.add_parser("apply")
    for key in ("source","pred","out","memory"):
        infer.add_argument(key,type=Path)
    a=cli.parse_args()
    fit(a.train,a.memory) if a.action=="fit" else apply(a.source,a.pred,a.out,a.memory)
