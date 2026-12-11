"""English typographic candidates with byte offsets into the unmodified UTF-8 input."""
import re

from frontend import POST_TAGS, TAG_BRIDGE

PARAGRAPH = re.compile(r"\S(?:[^\r\n]*?\S)?(?=[ \t]*(?:\r?$))", re.M)
MARK = re.compile(r"""["'“”‘’]""")
OPEN = {'"':'"', '“':'”', "'":"'", '‘':'’'}
APOSTROPHES = "'’‘"
SQUARE = re.compile(r"\[([^\[\]\r\n]+)\]")
FIELD = re.compile(r"^(?:(?:\[[^\]\n]{1,60}\]|[A-Z][\w’'-]*)[ \t]+){0,5}(?:[A-Za-z][\w’'-]*|\[[^\]\n]+\])\s*:\s*\S")
SPEECH_CUE = re.compile(r"\b(?:voice|words|whisper|memory|message|warning|reply|question|response|statement|said|asked|replied|thought|announced|shouted|told|read|wrote|declared|wondered|muttered|whispered)\b",re.I)


def paragraphs(text):
    return [m.group() for m in PARAGRAPH.finditer(text)]


def quoted_parts(s):
    matches=list(MARK.finditer(s))
    out=[]
    opening=None
    for j,m in enumerate(matches):
        i=m.start()
        mark=m.group()
        before=s[i-1] if i else ""
        after=s[i+1:i+2]
        if mark in APOSTROPHES and before.isalnum() and after.isalnum():
            continue
        if opening is None:
            if mark in OPEN and not before.isalnum() and after and not after.isspace():
                if mark in APOSTROPHES and re.match(r"(?i)(tis|twas|em|cause|til|twill)\b",s[i+1:]):
                    continue
                opening=(i,mark)
            continue
        start,opener=opening
        if i<=start+1:
            continue
        # A mismatched final quotation mark is common in converted books.
        terminal=not s[i+1:].strip()
        if mark!=OPEN[opener] and not terminal:
            continue
        if not before or before.isspace():
            continue
        if mark in APOSTROPHES and before.lower()=="s" and after.isspace():
            if re.match(r"\s+[a-z]",s[i+1:]) and any(m2.group()==mark for m2 in matches[j+1:]):
                continue
        out.append((start+1,i,"single" if opener in APOSTROPHES else "double"))
        opening=None
    if opening is not None:
        start,opener=opening
        if start+1<len(s):
            out.append((start+1,len(s),"single" if opener in APOSTROPHES else "double"))
    return out


def units(text):
    encoded=[0]
    for c in text:
        encoded.append(encoded[-1]+len(c.encode("utf-8")))
    candidates=[]
    previous=""
    for p,m in enumerate(PARAGRAPH.finditer(text),1):
        s=m.group()
        groups=[]
        if FIELD.match(s):
            groups=[([(0,len(s))],"field")]
        elif SQUARE.fullmatch(s):
            groups=[([(1,len(s)-1)],"bracket")]
        else:
            for a,b,style in quoted_parts(s):
                gap=s[groups[-1][0][-1][1]+1:a-1] if groups else ""
                if (groups and style==groups[-1][1] and 0<len(gap)<165 and TAG_BRIDGE.search(gap)
                    and (re.search(r"[,—–-]\s*$",gap) or any(t.match(gap) for t in POST_TAGS))):
                    groups[-1][0].append((a,b))
                else:
                    groups.append(([(a,b)],style))
            for token in SQUARE.finditer(s):
                a,b=token.span(1)
                if not any(left<=a<b<=right for parts,_ in groups for left,right in parts):
                    groups.append(([(a,b)],"inline-bracket"))
            if not groups and previous.rstrip().endswith(":") and SPEECH_CUE.search(previous) and len(s)<650:
                groups=[([(0,len(s))],"unquoted-cue")]
            if not groups and s.startswith(("—","–")) and len(s)>2 and s[1] not in "—–":
                a=1
                while a<len(s) and s[a].isspace():
                    a+=1
                if a<len(s):
                    groups=[([(a,len(s))],"dash")]
        for parts,style in sorted(groups):
            if not all(s[a:b].strip() for a,b in parts):
                continue
            spans=[[encoded[m.start()+a],encoded[m.start()+b]] for a,b in parts]
            candidates.append(dict(i=len(candidates)+1,p=p,spans=spans,
                                   text=" ".join(s[a:b] for a,b in parts),style=style))
        previous=s
    return candidates
