"""Resolve the owner of gendered English descriptions in narration and attributed speech."""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[2]/"Packages/BookVoiceHints/Sources/BookVoiceHints/Resources/role-model.json"
TOKEN = re.compile(r"[^\W\d_]+|\d+|[^\s]", re.UNICODE)
END = {".", "?", "!", "…", ";", "\n"}
SELF = {"i", "me", "myself"}


@lru_cache(maxsize=1)
def model():
    return json.loads(MODEL_PATH.read_bytes())


def tokens(text):
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + len(char.encode()))
    return [(m[0].lower().replace("’", "'"), offsets[m.start()], offsets[m.end()])
            for m in re.finditer(r"[^\W\d_]+|\d+|[^\s]|\n",text)]


def units(text, quotes):
    raw=text.encode()
    regions=sorted((a,b,q) for q in quotes for a,b in q["spans"])
    at=0
    for a,b,q in regions:
        if a<at or b>len(raw) or a>=b:raise ValueError("Invalid or overlapping quote spans")
        if a>at:yield at,raw[at:a].decode(),None
        if q["kind"] in ("speech","thought"):yield a,raw[a:b].decode(),q.get("speaker_id") or ""
        at=b
    if at<len(raw):yield at,raw[at:].decode(),None


def sentences(items):
    start=0
    for i,(word,_,_) in enumerate(items):
        if word not in END:continue
        if word=="." and i and items[i-1][0] in {"mr","mrs","ms","dr","sr","jr","mme","mlle"}:continue
        if start<i:yield items[start:i],word=="?"
        start=i+1
    if start<len(items):yield items[start:],False


def names_for(cast):
    options={}
    for person in cast:
        for label in [person["name"], *person.get("aliases",[])]:
            if not isinstance(label,str):continue
            key=tuple(w for w,_,_ in tokens(label))
            if key:options.setdefault(key,set()).add(person["id"])
    return {k:next(iter(v)) for k,v in options.items() if len(v)==1}


def roles_in(words, names, speaker, spec):
    """Collapse longest cast names and role terms to a common representation for the learned classifier."""
    out=[];i=0
    lengths=sorted({len(k) for k in names},reverse=True)
    while i<len(words):
        key=next((tuple(words[i:i+n]) for n in lengths if i+n<=len(words) and tuple(words[i:i+n]) in names),None)
        if key and len(key)>1 and words[i] in spec.get("honorifics",[]):
            out.append(("role",spec["terms"][words[i]],i))
            out.append(("person",names[key],i+1));i+=len(key);continue
        if key and (len(key)>1 or words[i] not in spec["terms"]):
            out.append(("person",names[key],i));i+=len(key);continue
        w=words[i]
        multi=" ".join(words[i:i+3])
        if multi in spec.get("phrases",{}):
            out.append(("role",spec["phrases"][multi],i));i+=3;continue
        if w=="miss" and i and words[i-1] in {"i","we","will","would","never","all","to","really"}:
            out.append(("verb",None,i));i+=1;continue
        if w in spec["terms"]: out.append(("role",spec["terms"][w],i))
        elif w in SELF and speaker:out.append(("self",speaker,i))
        else:out.append((spec["classes"].get(w,w),None,i))
        i+=1
    return out


def features(seq,anchor,cue):
    left,right=sorted((anchor,cue))
    between=[r[0] for r in seq[left+1:right]]
    side="before" if anchor<cue else "after"
    values={f"pos:{side}",f"distance:{min(len(between),7)}",f"anchor:{seq[anchor][0]}",
            f"path:{side}:"+"/".join(between[:10]),f"anchor_path:{seq[anchor][0]}:{side}:"+"/".join(between[:10])}
    for offset in (-3,-2,-1,1,2,3):
        for idx,key in ((anchor,"a"),(cue,"c")):
            pos=idx+offset
            word=seq[pos][0] if 0<=pos<len(seq) else "_"
            values.add(f"{key}{offset}:{side}:{word}")
    path=["A" if j==anchor else "R" if j==cue else seq[j][0] for j in range(left,right+1)]
    for size in (2,3,4):
        for j in range(len(path)-size+1):
            values.add("ng:"+side+":"+"/".join(path[j:j+size]))
    return sorted(values)


def self_reference(seq,anchor,cue,words):
    """A first-person mention must have a grammatical identity relation to the description."""
    lo,hi=sorted((anchor,cue))
    path=[r[0] for r in seq[lo+1:hi]]
    modifiers={"art","poss","adj","indeed","also","still","now","once","just","only","both","officially","born"}
    if cue<anchor:
        if path==["be"]:return words[seq[anchor][2]]=="me"
        return path==[","] and any(r[0]=="as" for r in seq[max(0,cue-7):cue])
    if words[seq[cue][2]+1:seq[cue][2]+3]==["'","s"]:return False
    if path[:1]==["'"]:path=path[1:]
    if path[:1]==["have"]:path=path[1:]
    if path[:2]==["identify","as"]:path=path[2:]
    elif path[:1] in (["be"],[","]):path=path[1:]
    else:return False
    for i,tag in enumerate(path):
        if tag in ("role","person") and path[i+1:i+3]==["'","be"] and all(w in modifiers for w in path[:i]):
            path=path[i+3:];break
    return all(word in modifiers for word in path)


def direct_self(seq,anchor,cue,words):
    if anchor>=cue or words[seq[anchor][2]]!="i":return False
    raw=words[seq[anchor][2]+1:seq[cue][2]]
    ending=words[seq[cue][2]+1:seq[cue][2]+2]
    return (raw[:1] in (["am"],["was"]) or raw[:2] in (["'","m"],["identify","as"])) and (
        not ending or ending[0] in {",","of","and","who","here","now","too","as"})


@lru_cache(maxsize=1)
def reporting_patterns(patterns):
    return [re.compile(p,re.IGNORECASE) for p in patterns]


def reporting_evidence(text,quotes,spec):
    """A directly adjoining reporting clause describes the independently attributed speaker."""
    data=text.encode();events=[]
    all_spans=sorted((a,b,q) for q in quotes for a,b in q["spans"])
    patterns=reporting_patterns(tuple(spec.get("reporting_patterns",[])))
    for i,(a,b,q) in enumerate(all_spans):
        if q["kind"]!="speech" or not q.get("speaker_id") or (q.get("confidence") or 0.)<.90:continue
        left=max(0,a-180,all_spans[i-1][1] if i else 0)
        right=min(len(data),b+180,all_spans[i+1][0] if i+1<len(all_spans) else len(data))
        before=data[left:a].decode(errors="ignore");after=data[b:right].decode(errors="ignore")
        for j,pattern in enumerate(patterns):
            passage=before if j==0 else after
            start=a-len(before.encode()) if j==0 else b
            match=pattern.search(passage)
            if not match:continue
            begin=start+len(passage[:match.start(1)].encode());end=begin+len(match[1].encode())
            events.append(dict(character_id=q["speaker_id"],form=spec["terms"][match[1].lower()],
                               start=begin,end=end,available_at=max(b,start+len(passage[:match.end()].encode())),
                               score=q["confidence"],reason="reporting-description"))
    return events


def evidence(text,cast,quotes,spec=None):
    spec=spec or model()
    names=names_for(cast);events=[]
    for offset,part,speaker in units(text,quotes):
        for items,question in sentences(tokens(part)):
            words=[w for w,_,_ in items]
            if question or not any(w in spec["terms"] or w in ("ma","non") for w in words):continue
            phrase=" "+" ".join(words)+" "
            if any(" "+s+" " in phrase for s in spec["veto"]):continue
            seq=roles_in(words,names,speaker,spec)
            for cue,(kind,form,source) in enumerate(seq):
                if kind!="role":continue
                votes={}
                for anchor,(typ,owner,_) in enumerate(seq):
                    if typ not in ("person","self") or abs(anchor-cue)>14:continue
                    if anchor<cue and words[source+1:source+3]==["'","s"]:continue
                    if typ=="self" and not self_reference(seq,anchor,cue,words):continue
                    z=spec["intercept"]+sum(spec["weights"].get(k,0.) for k in features(seq,anchor,cue))
                    if typ=="self" and direct_self(seq,anchor,cue,words):z=max(z,8.)
                    if (typ=="person" and anchor<cue and seq[anchor+1][0]=="be"
                        and self_reference(seq,anchor,cue,words) and words[source+1:source+2] in ([],[","],["of"])):
                        z=max(z,8.)
                    if owner not in votes or votes[owner][0]<z:votes[owner]=(z,typ)
                ordered=sorted(votes,key=lambda k:-votes[k][0])
                if not ordered:continue
                who=ordered[0];z,typ=votes[who]
                if z<spec["min_logit"] or len(ordered)>1 and z-votes[ordered[1]][0]<spec["margin"]:continue
                _,a,b=items[source]
                if " ".join(words[source:source+3]) in spec.get("phrases",{}):b=items[source+2][2]
                reason="self-description" if typ=="self" else "named-description"
                events.append(dict(character_id=who,form=form,start=a+offset,end=b+offset,reason=reason,
                                   available_at=offset+items[-1][2],score=1/(1+math.exp(-max(-40,min(40,z))))))
    return events+reporting_evidence(text,quotes,spec)
