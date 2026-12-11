"""English narration pronoun linker used by the standalone voice-hint layer."""
from bisect import bisect_right
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import unicodedata


MODEL = Path(__file__).resolve().parents[2] / "Packages/BookVoiceHints/Sources/BookVoiceHints/Resources/pronoun-coreference.json"
TOKEN = re.compile(r"\w+|[^\s\w]", re.UNICODE)
FORMS = {w:f for f,words in {
    "female":"she her hers herself", "male":"he him his himself",
    "they":"they them their theirs themself themselves"}.items() for w in words.split()}
SUBJECT = {"she","he","they"}
POSSESSIVE = {"her","his","their"}
REFLEXIVE = {"herself","himself","themself"}
BOUNDARY = {".","?","!"}
CLAUSE = {",",";",":","—","–","but","while","when","because","who","which"}
PREP = {"to","by","for","with","from","of","at","about","beside","near","against","toward","towards","behind","above","under"}
SUBORDINATE = set("where who which why when because whose whom that before after although until while since if whether as".split())
RELATIONS = set("mother father parent daughter son child sister brother sibling wife husband spouse partner aunt uncle cousin niece nephew grandmother grandfather friend teacher mentor pupil student employer employee boss assistant ally rival enemy companion commander captain guard prisoner guest host master servant".split())
PERCEPTION = set("saw see sees seen observed observe observes noticed notice notices studied studies watched watch watches admired admires glimpsed glimpses examined examines noticed assessed inspected recognized recognised admired regarded admired scrutinized scrutinised monitored heard hears measured registered identified detected".split())
OTHER = set("man woman child boy girl boys girls children guards guard man men women soldiers soldier companion companions stranger strangers people crowd group person persons someone somebody anyone anyone parents couple twins both everyone friends friend sister brother mother father aunt uncle wife husband daughter son visitor visitors captain officer maid servants servant teacher teachers enemies enemy prisoner prisoners workers team captives villagers others women men folks family".split())
VERBS = set("raised lowered nodded smiled sighed blinked shook waved brushed rubbed closed opened lifted crossed folded touched scratched bit pursed steadied straightened pulled tucked stretched clenched threw turned walked ran sat stood paused frowned laughed arrived entered stopped froze hesitated winced blinked bowed shrugged glanced stepped murmured whispered said answered replied asked".split())
BODY = set("head eyes eye arms arm hand hands face chin shoulders shoulder fists fist lips lip cheek cheeks neck brow brows eyebrow eyebrows hair jaw knees knee throat mouth tongue chest feet foot teeth fingers finger gaze breath nose".split())
ADDRESS = set("Mr Mrs Ms Miss Dr Prof Sir Lady Lord".casefold().split())
BODY_ACTION = set("tilted cocked bowed nodded shook raised lifted lowered turned bent craned closed opened widened narrowed blinked rolled rubbed scratched brushed wiped pursed bit clenched folded crossed stretched shrugged flexed snapped straightened twisted".split())
REFLEXIVE_ACTION = set("braced steadied caught composed collected introduced reminded dressed excused blamed seated hurt cut taught found find prepared pulled".split())
INTERACTION = set("trained training taught teaching greeted greeting thanked thanking invited inviting visited visiting rescued rescuing helped helping questioned questioning met meeting coached coaching followed following accompanied accompanying approached approaching comforted comforting".split())
MODIFIERS = set("currently already still just quietly briefly slowly gently slightly suddenly constantly often always recently finally carefully sometimes again".split())


def norm(s):
    return unicodedata.normalize("NFC",s.lower())


def token_matches(text):
    return list(TOKEN.finditer(text))


def masked_ranges(text,quotes,offsets):
    bounds = [(a,b) for q in quotes for a,b in q.get("spans",[]) if a<b]
    for pattern in (r'“[^”]*”',r'"[^"]*"',r"(?<!\w)‘[^’]*’(?!\w)",r"(?<!\w)'[^'\n]+'(?!\w)"):
        bounds.extend((offsets[m.start()],offsets[m.end()]) for m in re.finditer(pattern,text))
    combined=[]
    for a,b in sorted(bounds):
        if combined and a<=combined[-1][1]:combined[-1]=(combined[-1][0],max(b,combined[-1][1]))
        else:combined.append((a,b))
    return combined


class Passage:
    def __init__(self,text,cast,quotes,inside=False):
        offsets=[0]
        for ch in text:offsets.append(offsets[-1]+len(ch.encode()))
        mask=[] if inside else masked_ranges(text,quotes,offsets)
        m=token_matches(text)
        self.word=[norm(tok.group()) for tok in m]
        self.original=[tok.group() for tok in m]
        self.start=[offsets[tok.start()] for tok in m]
        self.end=[offsets[tok.end()] for tok in m]
        self.masked=[];self.sent=[];self.para=[]
        j=0;sent=0;para=0
        for i,tok in enumerate(m):
            while j<len(mask) and mask[j][1]<=self.start[i]:j+=1
            self.masked.append(j<len(mask) and mask[j][0]<self.end[i])
            if i:
                previous=self.word[i-1]
                if previous in BOUNDARY and not self.masked[i-1]:
                    if previous!="." or i<2 or self.word[i-2] not in ADDRESS:sent+=1
                gap=text[m[i-1].end():tok.start()]
                if gap.count("\n")>=2:
                    para+=1
                    if previous not in BOUNDARY:sent+=1
            self.sent.append(sent);self.para.append(para)
        forms={}
        for who in cast:
            for name in [who["name"],*who.get("aliases",[])]:
                if not isinstance(name,str):continue
                words=tuple(norm(t.group()) for t in token_matches(name))
                if words and words[0] not in FORMS and len(words)<=10:forms.setdefault(words,set()).add(who["id"])
        by_first={}
        for form,owners in forms.items():
            if len(owners)==1:by_first.setdefault(form[0],[]).append((form,next(iter(owners))))
        for variants in by_first.values():variants.sort(key=lambda t:-len(t[0]))
        self.mentions=[];self.cast_starts=set()
        i=0
        while i<len(m):
            for form,owner in by_first.get(self.word[i],[]):
                last=i+len(form)
                if tuple(self.word[i:last])==form:
                    if self.original[i][:1].isupper():self.cast_starts.add(i)
                    if not any(self.masked[i:last]):
                        self.mentions.append((i,last,owner));i=last;break
            else:i+=1
        self.mention_ends=[m[1] for m in self.mentions]

    def nearby(self,i):
        nearby={}
        stop=bisect_right(self.mention_ends,i)
        for index in range(stop-1,-1,-1):
            start,end,owner=self.mentions[index]
            if i-end>65 or self.sent[i]-self.sent[end-1]>2 or self.para[i]-self.para[end-1]>1:break
            nearby.setdefault(owner,[]).append((start,end,owner))
        return nearby

    def inputs(self,i,nearby):
        word=self.word
        for owner,candidates in nearby.items():
            a,b,_=candidates[0]
            gap=word[b:i];distance=len(gap);sentence=self.sent[i]-self.sent[b-1]
            left=word[a-1] if a else ""
            nextword=word[i+1] if i+1<len(word) else ""
            others=[m for other,ms in nearby.items() if other!=owner for m in ms]
            between=sum(1 for x,y,_ in others if x>=b)
            same=sum(1 for x,y,_ in others if self.sent[x]==self.sent[i])
            verb=sum(w in VERBS for w in gap)
            prevpron=sum(w in FORMS for w in gap)
            following=word[b] if b<len(word) else ""
            previous=[m for m in self.mentions if m[1]<=i]
            active_verb=following in VERBS|{"is","was","had","has","will","would","can","did","does","became","began","went","made","took","wrote","met","joined","won","moved","worked","played","returned","grew","found"} or following.endswith(("ed","ing"))
            features=[min(distance,65)/65,1/(1+distance),min(sentence,3)/3,
                      float(self.para[i]!=self.para[b-1]),min(between,4)/4,min(same,4)/4,
                      min(len(nearby),6)/6,min(len(candidates),4)/4,
                      float(left in PREP),float(a==0 or self.sent[a]!=self.sent[a-1]),
                      float(word[i] in SUBJECT),float(word[i] in POSSESSIVE),float(word[i] in REFLEXIVE),
                      min(sum(w in CLAUSE for w in gap),4)/4,min(verb,3)/3,min(prevpron,3)/3,
                      float("and" in gap),float("that" in gap),float(nextword in BODY),
                      float(bool(gap) and gap[0] in VERBS),float(left in ("and","or")),
                      float(any(w in PREP for w in gap)),min(sum(w in OTHER for w in gap),3)/3,
                      float(any(self.masked[b:i])),float(active_verb),float(following in {"'","’"}),
                      float(following in PREP),float(following in CLAUSE),float(left in CLAUSE),
                      float(previous and previous[0][2]==owner),min(sum(m[2]==owner for m in previous),7)/7,
                      float("his" in gap or "her" in gap or "their" in gap),
                      float(a>=2 and word[a-2] in PREP),float(left in ("a","an","the")),
                      float(any(self.sent[m[0]]==self.sent[a] for m in others)),
                      float(following in ("in","as","at","on")),float("with" in gap or "to" in gap),
                      float(i>0 and word[i-1] in ("that","because","when","where","since","as","and","but"))]
            yield owner,features


@lru_cache(maxsize=1)
def model():
    return json.loads(MODEL.read_bytes())


def ranking(passage,i,nearby,params):
    results=[]
    for owner,x in passage.inputs(i,nearby):
        score=params["bias"]
        for tree in params["trees"]:
            n=0
            while tree[n][0]>=0:
                feat,cut,left,right=tree[n]
                n=left if x[feat]<=cut else right
            score+=tree[n][1]
        p=1/(1+math.exp(-max(-50,min(50,score))))
        results.append((p,owner))
    return sorted(results,reverse=True)


def resolve(p,i,params):
    w=p.word;pron=w[i]
    if p.masked[i] or pron not in FORMS or i and w[i-1]=="/":return None
    near=p.nearby(i)
    if not near:return None
    latest=max(ms[0] for ms in near.values())
    a,b,who=latest
    gap=w[b:i];sentence=p.sent[i]-p.sent[b-1]
    nextword=w[i+1] if i+1<len(w) else ""
    # A name next to a conventional adjacent pronoun declaration explicitly identifies its owner.
    pairs={"she":"her","he":"him","they":"them"}
    if pron in pairs and w[i+1:i+3]==["/",pairs[pron]] and gap in (["("],["uses"],[",","who","uses"]):
        return who,"declared-pronouns",1.
    if pron in ("him","them","themselves","hers","theirs"):return None
    if pron=="her" and (not nextword.isalpha() or nextword in PREP|CLAUSE|FORMS.keys() or
                         nextword in {"a","an","the","and","was","is","then","up","down","back","out"} or
                         i and w[i-1] in PREP):return None
    if pron in POSSESSIVE and nextword!="own":
        if nextword in RELATIONS and any(v in {"is","was","were","are","be","been","became","become","remained"} for v in gap[-4:]):return None
        if sentence==0 and (any(v in PERCEPTION for v in gap) or any(v in POSSESSIVE for v in gap)):return None
    same_sentence=[m for options in near.values() for m in options if p.sent[m[0]]==p.sent[i]]
    previous=[m for options in near.values() for m in options if p.sent[m[0]]==p.sent[b-1]]
    subject_unique=len({m[2] for m in previous})==1
    local_words=w[max(0,a-9):i]
    local_start=next((k+1 for k in range(a-1,max(-1,a-18),-1) if p.sent[k]!=p.sent[a]),max(0,a-17))
    clause=w[local_start:i]
    unknown_actor=any(t in OTHER for t in clause)
    another_name=any(p.original[k][:1].isupper() and w[k].isalpha() and
                     w[k] not in FORMS and w[k] not in {"i","the","a","when","as","at","after","but","then"} and
                     not any(s<=k<e for s,e,_ in previous) for k in range(local_start,i))
    coordination=("and" in w[max(local_start,a-2):b+2] or "both" in clause)
    # An unrepresented or coordinated participant makes a name-only antecedent ranking unsafe.
    if coordination or any(p.masked[b:i]):return None
    competing=any(m[2]!=who for m in previous)
    if pron in POSSESSIVE|REFLEXIVE and sentence==0 and not competing and not unknown_actor and not another_name and len(gap)<=4 and not any(t in PREP|CLAUSE for t in gap):
        own=nextword=="own"
        body=nextword in BODY
        active=any(t in VERBS for t in gap) or own and any(t.endswith("ed") for t in gap)
        if (active or pron in REFLEXIVE and (not gap or len(gap)==1 and gap[0] not in FORMS)) and (own or body or pron in REFLEXIVE):
            return who,"subject-linked-possession",.98
    if pron in SUBJECT and sentence==1 and subject_unique and not unknown_actor and not another_name and p.para[i]-p.para[b-1]<=1 and len(gap)<=12:
        if gap and gap[-1] in BOUNDARY and gap[0] in VERBS and not any(t in CLAUSE|{"and","or"} for t in gap):
            return who,"continuing-subject",.97
    if FORMS[pron]=="they":return None
    # Single-name proximity alone cannot distinguish an unlisted/addressee referent.
    if len(near)<2 or competing and sentence>0 and pron in SUBJECT and len(gap)<10:return None
    if unknown_actor and len(gap)<5 or another_name and not gap:return None
    ranks=ranking(p,i,near,params)
    owner=near[ranks[0][1]][0]
    reference_gap=w[owner[1]:i]
    if pron in SUBJECT and any(t in SUBORDINATE for t in reference_gap):return None
    if pron in POSSESSIVE and sentence==0 and any(t in PREP for t in reference_gap[-3:]):return None
    if ranks[0][0]>=params["cutoff"] and ranks[0][0]-ranks[1][0]>=params["margin"]:
        return ranks[0][1],"learned-narrative-coreference",ranks[0][0]
    return None


def bound_subject(p,i):
    """A local predicate binds its own named subject, even when the previous sentence has other names."""
    w=p.word
    j=bisect_right(p.mention_ends,i)-1
    if j<0:return None
    a,b,who=p.mentions[j]
    if (i-b>10 or p.sent[a]!=p.sent[i] or any(p.masked[a:i+1]) or
        not p.original[a][:1].isupper()):return None
    if a and p.sent[a-1]==p.sent[a] and not p.masked[a-1] and w[a-1] not in BOUNDARY|{";",":"}:return None
    path=[v for v in w[b:i] if v not in MODIFIERS]
    if (w[i] in POSSESSIVE and i+1<len(w) and w[i+1] in BODY and
        len(path)==1 and path[0] in BODY_ACTION):
        return who,"named-body-action",.98,i+1
    if w[i] in POSSESSIVE and i+1<len(w) and w[i+1] in BODY and len(path)>=5:
        if (path[0] in BODY_ACTION and path[1]==w[i] and path[2] in BODY and
            path[3:-1] in ([",","then"],["and"],[",","and","then"],["and","then"]) and path[-1] in BODY_ACTION):
            return who,"coordinated-body-actions",.98,i+1
    if w[i] in REFLEXIVE:
        if (len(path)==1 and path[0] in REFLEXIVE_ACTION or
            len(path)==4 and path[0] in {"was","is","seemed","felt"} and
            path[1] in {"surprised","pleased","relieved","ashamed","afraid","startled","determined","ready"} and
            path[2]=="to" and path[3] in REFLEXIVE_ACTION):
            return who,"bound-narrative-reflexive",.99,i
    return None


def interaction(p,i):
    """Match the named object in a two-person interaction to a subsequent contrasting subject."""
    w=p.word
    if w[i] not in {"he","she"} or i==0:return None
    j=bisect_right(p.mention_ends,i)-1
    if j<0:return None
    a,b,who=p.mentions[j]
    if (i-b>64 or a<2 or b>=i or not p.original[a][:1].isupper() or
        w[a-1] not in INTERACTION or w[b] not in BOUNDARY):return None
    # Allow a single quoted turn between the two narration sentences.
    intervening=range(b+1,i)
    if (p.para[i]-p.para[b-1]>2 or any(not p.masked[k] for k in intervening) or
        any(w[k] in FORMS or w[k] in OTHER or k in p.cast_starts for k in intervening) or
        sum(p.masked[k] and not p.masked[k-1] for k in intervening)>1):return None
    subject=a-2
    while subject>=0 and a-subject<=8 and w[subject] in MODIFIERS|{"had","has","have","is","was","been","began","to"}:
        subject-=1
    opposite="he" if w[i]=="she" else "she"
    if subject<0 or w[subject]!=opposite or any(p.masked[subject:b]):return None
    # The second clause must independently refer back to the original actor as a distinct object.
    target="him" if opposite=="he" else "her"
    for k in range(i+1,min(i+24,len(w))):
        if (p.sent[k]!=p.sent[i] or p.masked[k] or w[k] in OTHER|SUBJECT|{"and","but","or","who","which"} or
            p.original[k][:1].isupper()):break
        if w[k]==target and w[k-1] in PREP:
            if target=="her" and k+1<len(w) and w[k+1].isalpha() and w[k+1] not in PREP|{"again","instead","too","quietly"}:continue
            return who,subject,k
    return None


def partner_events(p,scenes,bound):
    """Resolve the other participant only when the returning named actor has independent textual anchors."""
    events=[]
    for patient,subject,i,objective in scenes:
        w=p.word
        form=FORMS[w[subject]]
        for cue,owner in bound:
            if not (objective<cue<=objective+21 and FORMS[w[cue]]==form and owner!=patient):continue
            last=bisect_right(p.mention_ends,cue)-1
            name=p.mentions[last][0]
            gap=w[objective+1:name]
            if (not gap or gap[-1] not in BOUNDARY or any(v in BOUNDARY for v in gap[:-1]) or
                p.sent[name]!=p.sent[objective]+1 or p.para[name]-p.para[objective]>1 or
                any(p.masked[objective:name]) or any(t in OTHER|SUBJECT for t in gap) or
                any(p.original[k][:1].isupper() for k in range(objective+1,name))):continue
            if not any(j<subject and uid==owner and FORMS[w[j]]==form for j,uid in bound):continue
            possessive="his" if form=="male" else "her"
            for k in [subject,*(j for j in range(i+1,objective) if w[j]==possessive),objective]:
                events.append(dict(character_id=owner,form=form,start=p.start[k],end=p.end[k],
                                   available_at=p.end[min(cue+1,len(w)-1)],reason="grounded-dialogue-partner",score=.94))
            break
    return events


def _read(p,params,out,offset,availability,quoted=False,speaker=None,*,use_literary=False):
    prior=None;scenes=[];bound=[]
    for i,w in enumerate(p.word):
        if w not in FORMS:continue
        structural=None if p.masked[i] else bound_subject(p,i)
        if structural and not quoted:bound.append((i,structural[0]))
        if structural is None and not quoted and not p.masked[i]:
            scene=interaction(p,i)
            if scene:
                patient,subject,objective=scene
                scenes.append((patient,subject,i,objective))
                structural=(patient,"contrasting-participants",.95,min(objective+1,len(p.word)-1))
        linked=structural[:3] if structural else resolve(p,i,params)
        # A short subject-only continuation can revise the presentation of a formerly neutral character.
        if linked is None and not p.masked[i] and w in SUBJECT and prior is not None:
            j,owner=prior
            gap=p.word[j+1:i]
            if gap and gap[-1] in {"later","then","eventually","finally","now","again"}:gap=gap[:-1]
            if (p.sent[i]-p.sent[j]==1 and p.para[i]-p.para[j]<=1 and 2<=len(gap)<=5 and
                gap[0] in VERBS and gap[-1] in BOUNDARY and
                not any(t in OTHER|CLAUSE|{"and","or"} or t in FORMS for t in gap) and
                not any(p.masked[j:i]) and not any(j<m[0]<i for m in p.mentions) and
                not any(x[:1].isupper() for x in p.original[j+1:i] if norm(x) not in {"later","then","eventually","finally","now","again"})):
                linked=(owner,"continuing-pronoun",.96)
        if quoted and linked and linked[1]=="learned-narrative-coreference":linked=None
        if quoted and speaker and i>=2 and p.word[i-2:i]==["i","use"] and w in ("she","he","they"):
            pair={"she":"her","he":"him","they":"them"}[w]
            if p.word[i+1:i+3]==["/",pair]:linked=(speaker,"self-declared-pronouns",1.)
        horizon=None
        if linked is None and use_literary and not quoted and not p.masked[i] and FORMS[w]!="they":
            from reference.voice import literary_pronouns
            prediction=literary_pronouns.predict(p,i,literary_pronouns.model())
            if prediction:
                who,score=prediction
                linked=who,"learned-literary-coreference",score
                horizon=len(p.word)-1
        if linked:
            who,reason,score=linked
            latest=i+1
            if structural:latest=structural[3]
            elif horizon is not None:latest=horizon
            elif reason in ("declared-pronouns","self-declared-pronouns"):latest=i+2
            ready=offset+p.end[min(latest,len(p.word)-1)]
            out.append(dict(character_id=who,form=FORMS[w],start=offset+p.start[i],end=offset+p.end[i],
                            available_at=max(ready,availability),reason=reason,score=round(score,6)))
        if w in SUBJECT:prior=(i,linked[0]) if linked and horizon is None else None
    if scenes:
        # A grounded relation wins over an independent statistical guess at the same cue.
        partners=partner_events(p,scenes,bound)
        starts={e["start"] for e in partners}
        out[:]=[e for e in out if e["start"] not in starts]+partners


def evidence(text,cast,quotes,*,passage=None,use_literary=False):
    params=model();out=[]
    if passage is None:passage=Passage(text,cast,quotes)
    _read(passage,params,out,0,0,use_literary=use_literary)
    if use_literary:
        from reference.voice import discourse
        out.extend(discourse.evidence(passage,out))
    raw=text.encode();ids={c["id"] for c in cast}
    for q in quotes:
        spans=q.get("spans",[])
        if q.get("kind") not in ("speech","thought") or not spans:continue
        speaker=q.get("speaker_id") if q.get("speaker_id") in ids else None
        for a,b in spans:
            p=Passage(raw[a:b].decode(),cast,[],inside=True)
            _read(p,params,out,a,spans[-1][1],quoted=True,speaker=speaker)
    return sorted(out,key=lambda item:(item["available_at"],item["start"]))
