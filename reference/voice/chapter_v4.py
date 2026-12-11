"""Learned chapter-wide attribution of gendered narration to named cast members."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path

from reference.voice.coreference import Passage, FORMS, PREP, OTHER
from reference.voice.profile import apply_voice

MODEL = Path(__file__).resolve().parents[2] / "Packages/BookVoiceHints/Sources/BookVoiceHints/Resources/chapter-v4.json"
FORMS2 = ("female", "male")
GROUPS = {"she":"subject", "he":"subject", "himself":"reflexive", "herself":"reflexive",
          "him":"object", "his":"possessive", "her":"her"}
# Use symmetric observation types; "her" spans both accusative and possessive.
def form_group(p, i):
    w = p.word[i]
    if w == "her":
        return "possessive" if i+1 < len(p.word) and p.word[i+1].isalpha() and p.word[i+1] not in PREP else "object"
    return GROUPS.get(w, "other")


def evidence_features(text, cast, quotes, base):
    p = Passage(text,cast,quotes)
    stats = defaultdict(lambda: defaultdict(Counter))
    cue = {}
    for e in base["voice_events"]:
        form = e["form"]
        if form not in FORMS2:
            continue
        owner = e["character_id"]
        stats[owner][form]["event/" + e["reason"]] += 1
        stats[owner][form]["events"] += 1
        if (owner,form) not in cue or cue[owner,form][0] < e["score"]:
            cue[owner,form] = (e["score"], e["start"],e["end"])
    for i,w in enumerate(p.word):
        form = FORMS.get(w)
        if p.masked[i] or form not in FORMS2:
            continue
        lo = bisect_left(p.mention_ends, i-64)
        hi = bisect_right(p.mention_ends, i+65)
        near = {}
        for a,b,who in p.mentions[lo:hi]:
            if abs(p.sent[a]-p.sent[i])>3 or not p.original[a][:1].isupper():
                continue
            distance = max(0,a-i-1,i-b)
            if who not in near or distance < near[who][0]:
                near[who] = distance,a,b
        if not near:
            continue
        shortest = min(row[0] for row in near.values())
        for who,(distance,a,b) in near.items():
            left = b<=i
            gap = p.word[b:i] if left else p.word[i+1:a]
            between = any((b<=x<i or i<x<a) for _,x,y in near.values())
            sent = abs(p.sent[i]-p.sent[a])
            flags = [("one",len(near)==1),("same",sent==0),("nearest",distance==shortest),
                     ("undisturbed",not between),("subject",a==0 or p.sent[a]!=p.sent[a-1]),
                     ("preposition",a>0 and p.word[a-1] in PREP),("short",distance<=5),
                     ("names-only",not any(t in OTHER for t in gap)),("unquoted",not any(p.masked[min(b,i):max(a,i)]))]
            d = "near" if distance<=3 else "mid" if distance<=12 else "far"
            side = "before" if left else "after"
            role = form_group(p,i)
            weight = 1/(1+.08*distance+sent+.4*(len(near)-1))
            tally = stats[who][form]
            tally["any"] += weight
            for key in (side, role, str(sent), d, side+"/"+d+"/"+str(sent), side+"/"+role+"/"+str(sent)):
                tally[key] += weight
            for key,yes in flags:
                if yes:
                    tally[key] += weight
                    tally[key+"/"+side+"/"+role] += weight
            if (who,form) not in cue or cue[who,form][0] < .3*weight:
                cue[who,form] = (.3*weight,p.start[i],p.end[i])
    rows = {}
    for who,forms in stats.items():
        female,male = forms["female"],forms["male"]
        rows[who] = {k:math.log1p(male[k])-math.log1p(female[k]) for k in male.keys()|female.keys()}
    return rows,cue


@lru_cache(maxsize=1)
def params():
    return json.loads(MODEL.read_bytes())


def estimate(row, model):
    logit = sum(model["weights"].get(k,0.)*v for k,v in row.items())
    return ("male" if logit>0 else "female"),1/(1+math.exp(-min(abs(logit),50.)))


def apply_chapter_voice(doc,result,previous=None):
    enriched = apply_voice(doc,result,previous,chapter_review=True)
    quotes = result.get("quotes",result.get("rows",[]))
    rows,cues = evidence_features(doc["text"],result["cast"],quotes,enriched)
    model = params()
    decisions = {}
    for person in enriched["cast"]:
        who = person["id"]
        if who not in rows or enriched["voice_state"]["people"][who]["declared"] or person["gender_hint"]=="nonbinary":
            continue
        form,score = estimate(rows[who],model)
        old = person["gender_hint"]
        cutoff = model["replace"] if old else model["add"]
        if cutoff >= 1 or score < cutoff or old == form or (who,form) not in cues:
            continue
        _,a,b = cues[who,form]
        values = dict(voice_default=form,gender_hint=form,voice_basis="chapter-evidence",voice_provisional=True,
                      voice_confidence=round(score,6), voice_evidence=dict(chapter=doc.get("chapter",doc.get("number")),
                      start=a,end=b,reason="chapter-evidence",form=form))
        person.update(values)
        decisions[who] = values
    for quote in enriched["quotes"]:
        if quote.get("speaker_id") in decisions:
            quote.update(decisions[quote["speaker_id"]])
    if "rows" in result:
        enriched["rows"] = enriched["quotes"]
    enriched["voice_revision"] = "chapter-voices/v4"
    return enriched
