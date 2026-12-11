"""Estimate a cast member's voice from repeated chapter-level associations in narration."""
from bisect import bisect_left, bisect_right
from functools import lru_cache
import json
import math

from reference.voice.coreference import FORMS, SUBJECT, REFLEXIVE, POSSESSIVE, MODEL as GAP_MODEL

MODEL = GAP_MODEL.with_name("literary-voices.json")
DIMENSIONS = 11


def features(p):
    """Return signed male-minus-female evidence features and counts for each named character."""
    totals = {}
    mentions = {}
    sentences = {}
    cues = {}
    for i,word in enumerate(p.word):
        form = FORMS.get(word)
        if form not in ("male","female") or p.masked[i]:
            continue
        nearby = {}
        lo = bisect_left(p.mention_ends,i-19)
        hi = bisect_right(p.mention_ends,i+20)
        for a,b,who in p.mentions[lo:hi]:
            same = p.sent[a]==p.sent[i]
            if not p.original[a][:1].isupper() or abs(p.sent[a]-p.sent[i])>1:
                continue
            distance = max(i-b,a-i-1,0)
            weight = (1. if same else .35)/(1+.20*distance)
            if who not in nearby or weight>nearby[who][0]:
                nearby[who] = weight,a,b,same,distance
        total = max(1.,sum(item[0] for item in nearby.values()))
        for who,(weight,a,b,same,distance) in nearby.items():
            key = who,form
            values = totals.setdefault(key,[0.]*DIMENSIONS)
            weight /= total
            for k,belongs in enumerate((True,same,b<=i,word in SUBJECT,word in POSSESSIVE,
                                        word in REFLEXIVE,len(nearby)==1,distance<=5,
                                        same and b<=i and word in SUBJECT)):
                if belongs:
                    values[k] += weight
            if weight>=.12:
                mentions.setdefault(key,set()).add(a)
                sentences.setdefault(key,set()).add(p.sent[i])
                cues[key] = cues.get(key,0)+1
    for key,values in totals.items():
        values[9] = len(mentions.get(key,()))
        values[10] = len(sentences.get(key,()))
    result = {}
    for who in {uid for uid,_ in totals}:
        male = totals.get((who,"male"),[0.]*DIMENSIONS)
        female = totals.get((who,"female"),[0.]*DIMENSIONS)
        row = [math.log1p(a)-math.log1p(b) for a,b in zip(male,female,strict=True)]
        result[who] = row,{form:(cues.get((who,form),0),len(mentions.get((who,form),())))
                           for form in ("male","female")}
    return result


@lru_cache(maxsize=1)
def model():
    return json.loads(MODEL.read_bytes())


def decision(entry,params):
    row,support = entry
    z = sum(x*w for x,w in zip(row,params["weights"],strict=True))
    form = "male" if z>0 else "female"
    score = 1/(1+math.exp(-abs(z)))
    count,names = support[form]
    if not count or score<params["cutoff"]:
        return None
    return dict(gender=form,score=round(score,6),cue_count=count,name_mentions=names)


def predict(p,params=None):
    params = model() if params is None else params
    return {who:estimate for who,entry in features(p).items() if (estimate:=decision(entry,params))}
