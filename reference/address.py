"""Use first-person introductions and punctuated forms of address as evidence about conversational roles."""
import math
import re

TITLE=r"(?:(?:lady|lord|sir|captain|master|saint|miss|dr|ascended|awakened|professor|mr|mrs)\.?\s+)*"


def signals(line,name):
    if not name:return 0
    phrase=r"\b"+TITLE+re.escape(name.casefold())+r"\b"
    identified=re.search(r"\b(?:i am|i['’]m|my name is|you (?:may|can) call me)\s+"+phrase,line)
    if identified:return 1
    addressed=re.search(phrase+r"\s*[,!?]\s*(?:wait\b|listen\b|you\b|do\b|can\b|please\b)",line)
    addressed=addressed or re.search(r"[,!?]\s*(?:(?:my|dear)\s+)?"+phrase+r"\s*(?:[.,!?…]|$)",line)
    return -1 if addressed else 0


def apply(doc,base,strength,cutoff):
    raw=doc["text"].encode();quotes=list(base["quotes"])
    for i,q in enumerate(quotes):
        if q["kind"]!="speech" or q["confidence_basis"]!="contextual-reader":continue
        line=" ".join(raw[a:b].decode() for a,b in q["spans"]).casefold()
        slots=q["candidates"]
        dirs=[signals(line,c["name"]) for c in slots]
        if not any(dirs):continue
        scores=[max(.00001,c["probability"])*math.exp(strength*direction) for c,direction in zip(slots,dirs)]
        p=[s/sum(scores) for s in scores];k=max(range(len(slots)),key=p.__getitem__)
        owner=slots[k] if p[k]>=cutoff else {}
        quotes[i]=dict(q,speaker_label=owner.get("name"),speaker_id=owner.get("id"),status="assigned" if owner.get("id") else "unknown",
                       confidence=p[k],unknown_probability=next(p[j] for j,c in enumerate(slots) if c["id"] is None),
                       confidence_basis="context-and-address",candidates=[dict(c,probability=v) for c,v in zip(slots,p)])
    return dict(base,quotes=quotes)
