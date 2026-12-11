"""Raw-text features for the typed scene ranker. Reference data never enters this module."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import math
import re
import zlib

import numpy as np

import frontend
from v4.extract import PARAGRAPH
from v3 import frontend as upstream
from v3.infer import score as upstream_score


SLOTS = 18
HASH_SIZE = 8192
KINDS = ("speech", "thought", "system", "mention")
OFFSETS = (-3, -2, -1, 1, 2, 3)
WORDS = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[^\w\s]")
CAP = re.compile(r"\b[A-Z][\w'-]*")
SYSTEM_WORD = re.compile(r"(?:system|terminal|console|computer|interface|announcer|voice|screen|oracle|spell|notification|intercom|display|panel|menu|machine)",re.I)
TAG = re.compile(r"\b"+frontend.VERB+r"\b",re.I)
MENTAL = re.compile(r"\b(?:thought|wondered|mused|noticed|realized|realised|felt|heard|saw|remembered|watched|sensed|expected|looked|observed|imagined)\b",re.I)
ACTION = re.compile(r"^\W*(?:(?:suddenly|briefly|then|still|finally|also|just)\s+)?(?:[a-z]{2,}ed|stood|sat|put|felt|shook|took|saw|held|heard|could|was|had|did|gave|wore|turned|left|rose|went|stared|knelt)\b",re.I)
ROLE_PREFIX = re.compile(r"^(?:(?:the|mr|mrs|miss|dr|sir|lady|lord|master|captain|professor|saint|prince|princess|king|queen|commander|challenger|awakened|ascended)\.?\s+)+",re.I)
FIRST = re.compile(r"\b(?:I|me|my|mine|myself)\b",re.I)
SECOND = re.compile(r"\b(?:you|yours|your)\b",re.I)
ANON = re.compile(r"\b(?:someone|somebody|some voices?|many voices|several voices|one of (?:them|the)|a voice|from the crowd|an? (?:unknown|unfamiliar))\b",re.I)
TITLE = re.compile(r"\b(?:word|term|expression|phrase|nickname|known as|so-called|entitled|word for)\b",re.I)


@lru_cache(maxsize=24000)
def hash_token(token):
    return 1 + zlib.crc32(token.casefold().encode()) % (HASH_SIZE - 1)


def bow(s, n=24):
    words = WORDS.findall(s)
    if len(words) > n:
        words = words[:n//2] + words[-(n-n//2):]
    return [hash_token(w) for w in words] + [0]*(n-len(words))


def compact(x):
    return math.log1p(x)/4


def norm(s):
    return frontend.norm(s)


def _char_index(text):
    offsets = [0]
    for c in text:
        offsets.append(offsets[-1]+len(c.encode()))
    return offsets


def features(text, book, units, prior=None, device="cpu"):
    """Return one row per supplied UTF-8 unit; state contains raw inferred cast only."""
    ctx = upstream.analyze(text, book, (prior or {}).get("v3"))
    old = ctx["quotes"]
    scores = upstream_score(old, device=device) if old else []
    older = [(q,p) for q,p in zip(old,scores)]
    raw_counts = Counter((prior or {}).get("surface_counts",{}))
    mentions = defaultdict(list)
    for end, name in frontend._refs(text):
        mentions[name].append(end)
    counts = Counter({k:len(v) for k,v in mentions.items()})
    for name in sorted(set(CAP.findall(text))):
        if SYSTEM_WORD.fullmatch(name) and name not in mentions:
            found = list(re.finditer(r"\b"+re.escape(name)+r"\b",text))
            mentions[name] = [m.end() for m in found]
            counts[name] = len(found)
    scene = {k:sum(bool(MENTAL.search(text[end:end+55].split(".")[0])) for end in loc) for k,loc in mentions.items()}
    action = {k:sum(bool(ACTION.match(text[end:end+65])) for end in loc) for k,loc in mentions.items()}
    # Parameter-free priors also cover repeated environmental or literary personae.
    lead = counts.most_common(1)[0][0] if counts else ""
    folk = sorted(counts, key=lambda x:-(counts[x] + .7*scene[x] + .4*action[x]))
    prior_top = [n for n,_ in raw_counts.most_common(5)]
    past_systems = [n for n,_ in raw_counts.most_common() if SYSTEM_WORD.fullmatch(n)][:3]
    offsets = _char_index(text)
    lines=list(PARAGRAPH.finditer(text))
    starts=[line.start() for line in lines]
    stops=[line.end() for line in lines]
    from v4.student_discourse import Narrative
    narrative=Narrative(text,starts,stops,offsets,units,mentions)
    maxfreq = max(counts.values(), default=1)
    allrows = []
    for u in units:
        first,last = u["spans"][0][0],u["spans"][-1][1]
        s,e = bisect_left(offsets,first),bisect_left(offsets,last)
        p = max(0,bisect_right(starts,s)-1)
        q_para = text[starts[p]:stops[p]]
        before, after = text[starts[p]:s],text[e:stops[p]]
        prev = text[starts[p-1]:stops[p-1]] if p else ""
        nex = text[starts[p+1]:stops[p+1]] if p+1<len(starts) else ""
        utext = u["text"]
        style = u["style"].casefold()
        window_before,window_after = (prev[-245:]+" "+before[-130:]),(after[:130]+" "+nex[:245])
        char = text[s-1:s]
        double = char in ('"', "“", "”") or "double" in style
        single = char in ("'", "‘", "’") or "single" in style
        bracket = char == "[" or "bracket" in style
        display = bool(re.match(r"^\s*(?:\[[^\]]+\]\s+)?[\w][\w '\-]{0,40}:\s*\S",q_para))
        qwords = utext.split()
        un = [double,single,bracket,display,"field" in style, "recall" in style, "bare" in style,
              bool(q_para.strip().startswith(('"',"'","“","‘","["))), bool(q_para.strip().endswith(('"',"'","”","’","]"))),
              bool(before[:-1].strip()),bool(after[1:].strip()),bool(TAG.search(window_before)),bool(TAG.search(window_after)),
              bool(MENTAL.search(window_before)),bool(TITLE.search(before)),bool(ANON.search(window_before)),bool(ANON.search(window_after)),
              bool(FIRST.search(utext)),bool(SECOND.search(utext)),"?" in utext,"!" in utext,":" in utext, utext.endswith(("…","...")),
              bool(qwords and len(qwords)<=4), compact(len(qwords)),compact(len(before.strip())),compact(len(after.strip())),
              prev.rstrip().endswith(":"),bool(SYSTEM_WORD.search(window_before)), bool(SYSTEM_WORD.search(window_after)),
              "*" in prev[:5], s/max(len(text),1), len(u["spans"])>1]
        match = next(((row,probs) for row,probs in older if row["spans"]==u["spans"]),None)
        if match is None:
            match = next(((row,probs) for row,probs in older if row["spans"][0][0] == first or row["spans"][-1][1] == last),None)
        v3 = {}
        probs = [1.]
        if match:
            row,probs = match
            v3={c["name"]:(val,c["signals"]) for c,val in zip(row["candidates"],probs[1:])}
        un += [match is not None, probs[0],max(probs[1:],default=0)]
        alternatives = set(v3).union(folk[:6],prior_top,past_systems)
        proximity = {}
        for name, loc in mentions.items():
            idx = bisect_right(loc,s)
            a = s-loc[idx-1] if idx else 1000000
            j = bisect_left(loc,e)
            b = loc[j]-e if j<len(loc) else 1000000
            proximity[name] = (a,b)
            if min(a,b)<550 or SYSTEM_WORD.fullmatch(name):
                alternatives.add(name)
        def rank(name):
            left,right=proximity.get(name,(1e6,1e6))
            return (int(name in v3)*6 + int(name in folk[:3])*4 + int(bool(SYSTEM_WORD.fullmatch(name)))*3
                    + 3/(1+min(left,right)/140) + compact(counts[name]) + compact(raw_counts[name])*.2)
        cands = sorted(alternatives,key=lambda name:(-rank(name),name))[:SLOTS]
        # A null row has all mask bits off and is scored only by the explicit unknown head.
        vals = []
        for name in cands:
            loc = mentions.get(name,[])
            a,b = proximity.get(name,(1e6,1e6))
            vi,vs = v3.get(name,(0.,[0.]*len(upstream.SIGNAL_NAMES)))
            cname = norm(name)
            pre = [pos for pos in loc if offsets[max(0,pos-len(name))] < first and abs(pos-s)<1300]
            pre_nearest=pre[-1] if pre else -9999
            short_n = len(name.split()) == 1
            prop = bool(SYSTEM_WORD.fullmatch(name)) or (len(name.split())>1 and bool(SYSTEM_WORD.search(name)))
            cf = [vi, name in v3, name==lead, name in folk[:2], counts[name]/maxfreq,compact(counts[name]),
                  compact(raw_counts[name]),compact(scene.get(name,0)),compact(action.get(name,0)),prop,short_n,
                  1/(1+a/90),1/(1+b/90),1/(1+a/420),1/(1+b/420),float(cname in norm(before)),
                  float(cname in norm(after)),float(cname in norm(prev)),float(cname in norm(nex)),
                  float(cname in norm(utext)), bool(re.search(r"(?:^|[,!?]\s*)"+re.escape(name)+r"\s*[,!?]",utext,re.I)),
                  bool(re.search(r"\b"+re.escape(name)+r"\b[^.!?]{0,35}\b"+frontend.VERB+r"\b",window_before,re.I)),
                  bool(re.search(r"\b"+re.escape(name)+r"\b[^.!?]{0,35}\b"+frontend.VERB+r"\b",window_after,re.I)),
                  bool(pre and ACTION.match(text[pre_nearest:pre_nearest+65])),bool(pre and MENTAL.search(text[pre_nearest:pre_nearest+40])),
                  compact(len(pre)), int(name in prior_top)] + list(vs)
            vals.append(cf+narrative.signals(name,p,utext))
        allrows.append(dict(unit=u,p=p,un=un,words=[bow(utext),bow(window_before),bow(window_after),bow(style)],
                            names=cands, cand=vals, ids=[hash_token(name) for name in cands]))
    raw_counts.update(counts)
    return allrows, dict(surface_counts=dict(raw_counts),v3=ctx["state"])
