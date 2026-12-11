"""Narrative subject and turn-continuity cues shared across character names and books."""
import re
from math import exp

# These predicates describe the person taking a turn, including beats between a speaker's paragraphs.
BEAT=r"(?:said|asked|added|continued|answered|replied|explained|declared|spoke|whispered|muttered|shouted|sighed|paused|hesitated|shook|blinked|nodded|scoffed|shrugged|frowned|grinned|smiled|laughed|coughed|cleared|raised|pursed|gritted|grimaced|stared|flinched|snorted)"
START=r"(?:^|[.!?…][\"”']?\s+|\n\s*)"
ADVERB=r"(?:\s+(?:then|finally|slightly|slowly|quietly|briefly|suddenly|softly|calmly|eventually|just|merely))?"
APPOS=r"(?:\s*,[^,.!?\n]{1,28},)?"
def cue(raw,a,b,names,previous=None):
    left=raw[max(0,a-1200):a].decode(errors="ignore").rstrip(' "\'“‘\t\r\n')
    last=left.split("\n")[-1].strip()
    if not last or len(last)>320:return {}
    scored={}
    for name in names:
        if not name:continue
        pattern=START+re.escape(name)+APPOS+ADVERB+r"\s+"+BEAT+r"\b"
        match=list(re.finditer(pattern,last,flags=re.I))
        if match and len(last)-match[-1].end()<145:
            scored[name]=1
        if re.search(r"\b"+re.escape(name)+r"['’]s(?:\s+[\w-]+){0,3}\s+voice\s*[:.]?$",last,re.I):
            scored[name]=1
    if not scored and previous and previous.get("speaker_label") and previous["speaker_label"] in names:
        gap=raw[previous["spans"][-1][1]:a].decode().strip(" \"'“”‘’\t\r\n")
        # A continuation verb connects two turns. A reaction alone can introduce a different speaker.
        if len(gap)<240 and re.fullmatch(r"(?:He|She|They) (?:(?:paused|hesitated|stopped)[, ]+(?:then |and )?(?:said|added|continued)|went on|continued|added)(?:[^.!?\n]{0,80})[.:,]?",gap,re.I):
            scored[previous["speaker_label"]]=1
    return scored if len(scored)==1 else {}

def adjust(base,text,strength):
    if not strength:return base
    raw=text.encode();quotes=[]
    for q in base["quotes"]:
        if q["kind"]!="speech" or q.get("confidence_basis")!="phone-v4-mixture":
            quotes.append(q);continue
        cands=q["candidates"];cues=cue(raw,q["spans"][0][0],q["spans"][-1][1],[c["name"] for c in cands],quotes[-1] if quotes else None)
        if not cues:
            quotes.append(q);continue
        values=[c["probability"]*exp(strength*cues.get(c["name"],0)) for c in cands]
        z=sum(values);cs=[dict(c,probability=v/z) for c,v in zip(cands,values,strict=True)]
        top=max(cs,key=lambda c:c["probability"]);uid=top["id"]
        quotes.append(dict(q,candidates=cs,speaker_label=top["name"],speaker_id=uid,status="assigned" if uid else "unknown",confidence=top["probability"],unknown_probability=next((c["probability"] for c in cs if c["id"] is None),0.),confidence_basis="phone-v4-narrative-beat"))
    return dict(base,quotes=quotes)
