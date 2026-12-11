"""Rank repeated local cast mentions around a gendered narrative pronoun."""
from bisect import bisect_left, bisect_right
from functools import lru_cache
import json
import math

from reference.voice.coreference import (
    BODY, BOUNDARY, CLAUSE, FORMS, OTHER, PERCEPTION, PREP, REFLEXIVE, SUBJECT,
    SUBORDINATE, VERBS, bound_subject, MODEL as GAP_MODEL,
)

MODEL=GAP_MODEL.with_name("literary-pronouns.json")
WINDOW=64
AUX=set("am is are was were be been being have has had do does did could would should can will might must".split())
CONNECT=set("and or both either neither nor".split())
TITLES={"mrs":"female","miss":"female","ms":"female","madam":"female","lady":"female","queen":"female",
        "princess":"female","duchess":"female","countess":"female","mr":"male","sir":"male","lord":"male",
        "king":"male","prince":"male","duke":"male","baron":"male"}


def chapter_signals(p):
    """Pool independent textual clues around recurring names. Exclude the scored pronoun's own vote."""
    if hasattr(p,"literary_signals"):return p.literary_signals
    totals={};votes={}
    def tally(who,form,strong,amount):
        key=(who,form,strong)
        totals[key]=totals.get(key,0.)+amount
    for a,b,who in p.mentions:
        if not p.original[a][:1].isupper():continue
        title=p.word[a] if b>a+1 else ""
        j=a-1
        if j>=0 and p.word[j]==".":j-=1
        if title not in TITLES and j>=0 and not p.masked[j] and p.original[j][:1].isupper():title=p.word[j]
        if title in TITLES:tally(who,TITLES[title],True,1.)
    for j,w in enumerate(p.word):
        form=FORMS.get(w)
        if form not in ("male","female") or p.masked[j]:continue
        bound=bound_subject(p,j)
        if bound:tally(bound[0],form,True,1.)
        lo=bisect_left(p.mention_ends,j-19);hi=bisect_right(p.mention_ends,j+20)
        near={}
        for a,b,who in p.mentions[lo:hi]:
            if not p.original[a][:1].isupper() or abs(p.sent[a]-p.sent[j])>1:continue
            distance=max(j-b,a-j-1,0)
            weight=(1. if p.sent[a]==p.sent[j] else .35)/(1+distance*.20)
            near[who]=max(weight,near.get(who,0.))
        total=max(1.,sum(near.values()))
        for who,weight in near.items():
            amount=weight/total
            tally(who,form,False,amount)
            votes[(j,who)]=amount
    p.literary_signals=totals,votes
    return p.literary_signals


def word_class(w):
    if w in BOUNDARY:return 1
    if w in CLAUSE or w in SUBORDINATE:return 2
    if w in CONNECT:return 3
    if w in SUBJECT:return 4
    if w in FORMS:return 5
    if w in PREP:return 6
    if w in AUX:return 7
    if w in BODY:return 8
    if w in OTHER:return 9
    if w in PERCEPTION:return 10
    if w in VERBS:return 11
    if w in {"a","an","the"}:return 12
    if w.endswith("ed"):return 13
    if w.endswith("ing"):return 14
    if w in {"’","'"}:return 15
    return 0


def candidates(p,i):
    if p.masked[i] or p.word[i] not in FORMS or FORMS[p.word[i]]=="they":return []
    lo=bisect_left(p.mention_ends,i-WINDOW+1)
    hi=bisect_right(p.mention_ends,i+WINDOW)
    groups={}
    for a,b,who in p.mentions[lo:hi]:
        if (a<i-WINDOW or not p.original[a][:1].isupper() or
            abs(p.sent[a]-p.sent[i])>4 or abs(p.para[a]-p.para[i])>4):continue
        groups.setdefault(who,[]).append((a,b))
    w=p.word
    if not groups:return []
    totals,votes=chapter_signals(p)
    if not hasattr(p,"literary_voice_scores"):
        from reference.voice import literary_voices
        weights=literary_voices.model()["weights"]
        p.literary_voice_scores={uid:sum(a*b for a,b in zip(row,weights,strict=True))
                                 for uid,(row,_) in literary_voices.features(p).items()}
    form=FORMS[w[i]];other="female" if form=="male" else "male"
    agreement=1 if form=="male" else -1
    def signals(who):
        same=max(0.,totals.get((who,form,False),0.)-votes.get((i,who),0.))
        diff=totals.get((who,other,False),0.)
        return [totals.get((who,form,True),0.),totals.get((who,other,True),0.),
                same,diff,(same+1)/(same+diff+2)]
    def cat(j):
        return word_class(w[j]) if 0<=j<len(w) else -1
    def side(m,others):
        if m is None:return [0]*16
        a,b=m
        left,right=(b,i) if b<=i else (i+1,a)
        gap=w[left:right]
        return [1, len(gap),abs(p.sent[a]-p.sent[i]),abs(p.para[a]-p.para[i]),
                sum(left<=k<right for k in others),sum(v in FORMS for v in gap),
                sum(v in OTHER for v in gap),sum(v in PREP for v in gap),
                sum(v in SUBORDINATE|CONNECT for v in gap),int(any(p.masked[left:right])),
                int(a==0 or p.sent[a]!=p.sent[a-1]),cat(a-1),cat(b),cat(b+1),
                int(any(v in PERCEPTION for v in gap)),int(any(v in BOUNDARY for v in gap))]
    result=[]
    for who,occurrences in groups.items():
        personal=signals(who)
        if personal[0]==0 and personal[2]<.15:continue
        if personal[1]>0 and personal[0]==0:continue
        before=[m for m in occurrences if m[1]<=i]
        after=[m for m in occurrences if m[0]>i]
        others=[a for uid,ms in groups.items() if uid!=who for a,_ in ms]
        row=[len(groups),len(others),len(before),len(after),int(w[i] in SUBJECT),
             int(w[i] in REFLEXIVE),int(w[i] in {"him","hers"}),cat(i-1),cat(i+1),cat(i+2)]
        row+=side(before[-1] if before else None,others)
        row+=side(after[0] if after else None,others)
        rivals=[signals(uid) for uid in groups if uid!=who]
        row+=personal+[max((r[k] for r in rivals),default=0.) for k in (0,1,4)]
        row+=[agreement*p.literary_voice_scores.get(who,0.),
              max((agreement*p.literary_voice_scores.get(uid,0.) for uid in groups if uid!=who),default=0.)]
        result.append((who,row))
    return result


@lru_cache(maxsize=1)
def model():
    return json.loads(MODEL.read_bytes())


def probability(row,params):
    logit=params["bias"]
    for tree in params["trees"]:
        n=0
        while tree[n][0]>=0:
            feature,cut,left,right=tree[n]
            n=left if row[feature]<=cut else right
        logit+=tree[n][1]
    return 1/(1+math.exp(-max(-50,min(50,logit))))


def predict(p,i,params):
    scores=sorted(((probability(row,params),who) for who,row in candidates(p,i)),reverse=True)
    if not scores:return None
    score,who=scores[0]
    second=scores[1][0] if len(scores)>1 else 0.
    if score>=params["cutoff"] and score-second>=params["margin"]:return who,score
    return None
