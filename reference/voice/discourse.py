"""Resolve remaining gendered narration pronouns against people active in the surrounding scene."""
from bisect import bisect_left, bisect_right
from functools import lru_cache
import json
import math

from reference.voice import literary_voices
from reference.voice.coreference import FORMS, OTHER, POSSESSIVE, SUBJECT

MODEL = literary_voices.MODEL.with_name("discourse-pronouns.json")
WINDOW = 220
SPEECH = set("said says asked asks replied replies answered answers whispered whispers shouted shouts "
             "murmured murmurs cried cries exclaimed exclaims called calls muttered mutters added adds".split())


class Scene:
    def __init__(self,p,events,*,grounded=True):
        self.p = p
        self.grounded = grounded
        self.occupied = {e["start"] for e in events}
        self.strong = {}
        self.references = []
        index = {start:i for i,start in enumerate(p.start)}
        for e in events:
            i = index.get(e["start"])
            if i is None or p.masked[i] or e["form"] not in ("male","female"):
                continue
            uid,form = e["character_id"],e["form"]
            learned = e["reason"]=="learned-literary-coreference"
            if not learned:
                self.strong.setdefault(uid,set()).add(form)
            self.references.append((i,uid,form,.7*e["score"] if learned else 1.))
        self.references.sort()
        self.ref_positions = [r[0] for r in self.references]
        self.names = []
        for a,b,who in p.mentions:
            if not p.original[a][:1].isupper():
                continue
            # Derive a dialogue tag from raw prose. Gold quote speaker IDs are never read.
            tag = ((b<len(p.word) and not p.masked[b] and p.word[b] in SPEECH) or
                   (a>0 and not p.masked[a-1] and p.word[a-1] in SPEECH))
            self.names.append((a,who,tag))
        self.name_positions = [r[0] for r in self.names]
        if hasattr(p,"literary_voice_scores"):
            self.voice = p.literary_voice_scores
        else:
            weights = literary_voices.model()["weights"]
            self.voice = {uid:sum(a*b for a,b in zip(row,weights,strict=True))
                          for uid,(row,_) in literary_voices.features(p).items()}

    def candidates(self,i):
        p = self.p
        form = FORMS.get(p.word[i])
        if form not in ("male","female") or p.masked[i] or p.start[i] in self.occupied:
            return []
        other = "male" if form=="female" else "female"
        def distance(j):
            ds,dp = abs(p.sent[i]-p.sent[j]),abs(p.para[i]-p.para[j])
            if ds>12 or dp>10:
                return 0.
            return 1/(1+abs(i-j)/24+.15*ds+.35*dp)
        people = {}
        # Per person accumulate earlier/later name proximity, name mass, tagged speech, and
        # earlier/later anchored pronouns plus the strongest opposite-form anchor.
        lo = bisect_left(self.name_positions,i-WINDOW)
        hi = bisect_right(self.name_positions,i+WINDOW)
        for j,uid,tag in self.names[lo:hi]:
            d = distance(j)
            if not d:
                continue
            v = people.setdefault(uid,[0.]*7)
            direction = int(j>i)
            v[direction] = max(v[direction],d)
            v[2] += d
            if tag:
                v[3] = max(v[3],d)
        lo = bisect_left(self.ref_positions,i-WINDOW)
        hi = bisect_right(self.ref_positions,i+WINDOW)
        for j,uid,ref_form,strength in self.references[lo:hi]:
            d = strength*distance(j)
            if not d:
                continue
            v = people.setdefault(uid,[0.]*7)
            field = 6 if ref_form!=form else 4+int(j>i)
            v[field] = max(v[field],d)
        mass = max(1.,sum(v[2] for v in people.values()))
        nearby_actors = sum(p.word[j] in OTHER for j in range(max(0,i-12),min(len(p.word),i+13))
                            if not self.grounded or not p.masked[j])
        result = []
        for uid,v in people.items():
            rivals = [r for key,r in people.items() if key!=uid]
            anchors = self.strong.get(uid,set())
            signed = self.voice.get(uid,0.)*(1 if form=="male" else -1)
            row = [math.tanh(signed/2),int(form in anchors)-int(other in anchors),
                   v[0],v[1],v[2]/mass,v[3],v[4],v[5],v[6],
                   max((max(r[0],r[1]) for r in rivals),default=0.),
                   max((max(r[4],r[5]) for r in rivals),default=0.),
                   math.log1p(len(rivals)),math.log1p(nearby_actors),
                   float(p.word[i] in SUBJECT),float(p.word[i] in POSSESSIVE),
                   math.log1p(v[2])]
            result.append((uid,row))
        return result


@lru_cache(maxsize=1)
def model():
    return json.loads(MODEL.read_bytes())


def decision(options,params,*,grounded=True):
    ranked = []
    for who,row in options:
        z = params["bias"]+sum(a*b for a,b in zip(row,params["weights"],strict=True))
        score = 1/(1+math.exp(-max(-50.,min(50.,z))))
        ranked.append((score,who,row))
    ranked.sort(reverse=True)
    if not ranked:
        return None
    score,who,row = ranked[0]
    if grounded and not (row[6] or row[7] or (row[1]>0 and (row[2] or row[3]))):
        return None
    if score>=params["cutoff"] and score-(ranked[1][0] if len(ranked)>1 else 0.)>=params["margin"]:
        return who,score
    return None


def evidence(p,anchors,params=None,*,grounded=True):
    params = model() if params is None else params
    scene = Scene(p,anchors,grounded=grounded)
    out = []
    for i,word in enumerate(p.word):
        if word not in FORMS:
            continue
        link = decision(scene.candidates(i),params,grounded=grounded)
        if link:
            who,score = link
            out.append(dict(character_id=who,form=FORMS[word],start=p.start[i],end=p.end[i],
                            available_at=p.end[-1],reason="learned-discourse-coreference",score=round(score,6)))
    return out
