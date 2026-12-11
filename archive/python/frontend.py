"""English quotation, character, and candidate inference using only raw UTF-8 text."""
from __future__ import annotations

import bisect
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict, deque


TITLE = r"(?:Mr|Mrs|Ms|Dr|Prof|St)\.|(?:Miss|Mr|Mrs|Ms|Dr|Sir|Lady|Lord|Captain|Colonel|Major|Aunt|Uncle|Professor|Reverend|Detective|Inspector|Prince|Princess|King|Queen)"
WORD = r"[A-ZÀ-Þ][a-zà-ÿ]+(?:[-’'][A-ZÀ-Þ]?[a-zà-ÿ]+)*"
NAME = rf"(?:(?:{TITLE})[ \t\n]+)?{WORD}(?:[ \t]+{WORD}){{0,2}}"
NAMES = re.compile(rf"(?<![\w’']){NAME}\b")
VERB = (r"(?:said|says|asked|asks|answered|answers|replied|replies|cried|cries|shouted|"
        r"whispered|whispers|called|calls|exclaimed|added|adds|began|continued|returned|"
        r"remarked|observed|murmured|muttered|demanded|suggested|declared|insisted|"
        r"interrupted|repeated|responded|inquired|enquired|pleaded|protested|explained|proceeded|"
        r"agreed|admitted|ejaculated|sighed|yelled|screamed|growled|snapped|told|"
        r"thought|thinks|wondered|mused|reflected)")
THOUGHT = {"thought","thinks","wondered","mused","reflected"}
SUBJ = rf"(?:{NAME}|(?i:he|she|they|I|we))"
VERBAL = rf"(?:(?i:[a-z]+ly)\s+)?(?P<verb>(?i:{VERB}))\b"
TAG_BODY = rf"(?P<subject>{SUBJ})\s+{VERBAL}"
TAG_INVERSION = rf"{VERBAL}\s+(?P<subject>{SUBJ})\b"
POST_TAGS = [re.compile(r"^[\s,;:—–-]*" + expr) for expr in (TAG_BODY,TAG_INVERSION)]
PRE_TAGS = [re.compile(r"(?<!\w)" + expr + r"(?:\s+(?i:[a-z]+ly))?\s*[,;:—–-]\s*$")
            for expr in (TAG_BODY,TAG_INVERSION)]
TAG_BRIDGE = re.compile(rf"\b(?i:{VERB})\b")
NICK = re.compile(rf"(?P<name>{NAME})\s*[(,]?\s*(?i:(?:was\s+|is\s+)?(?:also\s+known\s+as|went\s+by|goes\s+by|nicknamed|called\s+by\s+(?:the|her|his|their)\s+(?:pet\s*name|nickname)))\s+[“\"‘']?(?P<alias>{NAME})\b")
BLOCK = re.compile(r"\r?\n[ \t]*\r?\n")
HEADING = re.compile(r"(?im)^[ \t]*(?:chapter|book|part)\s+(?:[ivxlcdm]+|\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b[^\n]{0,80}$")
ROMAN_HEADING = re.compile(r"(?m)^[ \t]*(?:[IVXLCDM]+|\d+)[.]?[ \t]*\r?$")
MARK = re.compile(r"""["“”'‘’]""")
CLOSER = {'"':'"', '“':'”', "'":"'", '‘':'’'}
SYSTEM = re.compile(r"(?m)^[ \t]*\[([^\[\]\r\n]{1,600})\][ \t]*\r?$")
STOP = set("""a about above absolutely actually after again ah alack alas all almost already also although always am
an and another any anybody anyone anything are aren't around as at away ay aye back bad be because been before
being besides best better blessed bless both bring but by bye call came can can't cannot certainly chapter
christ come comes coming could couldn't curse damn dare dear dearest did didn't do does doesn't doing don't
done down during each either else enough even ever every everybody everyone everything exactly excellent except
excuse fair fancy far farewell father fellow few finally fine first for forgive four friend from further get
give go god good goodness gracious great had hadn't half has hasn't have haven't having he he'd he'll he's
hear heaven heavens hello help her here here's herself hey hi him himself his hold home hope how however
huh hush i i'd i'll i'm i've if imagine indeed inside instead into is isn't it it'd it'll it's its itself
just keep kind knew know last later least leave left less let let's like little long look lord love lovely
made make man many may maybe me meanwhile might mine more morning most mother much must mustn't my myself
nay near nearly need neither never next nice no nobody none nonsense nor not nothing now nowadays of off often
oh on once one only or other others ought our ours out outside over own pardon part perhaps pity please poor
pretty pray precisely pray quite really remember replied right said same say says see seem sensible seriously
shall shan't she she'd she'll she's should shouldn't silence since sit so some somebody someone something
sometimes soon sorry speak still stop such suddenly suppose surely take tell ten terrible thank thanks that
that's the their them themselves then there there's therefore these they they'd they'll they're they've thing
think this those though three through thus till time to today together told tomorrow tonight too true truly try
turn two under understand unless until up upon us use usually very wait walk want was wasn't way we we'd
we'll we're we've well went were weren't what what's whatever when whenever where whereas whether which while
who who's whoever whom whose why will wish with without won't wonderful would wouldn't wrong year yes yesterday yet
you you'd you'll you're you've young your yours yourself yourselves silence said cried asked answered thought in
yes aye tis twas hath thee thou thy thine nay eh ho ha hallo humph indeed shh poo ohh bah hah fiddlesticks""".split())
BARE_TITLES = set("mr mrs ms miss dr sir lady lord captain colonel major aunt uncle professor reverend detective inspector prince princess king queen st prof".split())


def norm(name):
    return " ".join(unicodedata.normalize("NFKC", name).casefold().replace("’", "'").replace(".", "").split())


def clean_name(value):
    words = value.strip().split()
    while words and norm(words[0]) in STOP and norm(words[0]) not in BARE_TITLES:
        words.pop(0)
    if not words or norm(words[-1]) in STOP or norm(words[-1]) in BARE_TITLES:
        return None
    words[-1] = re.sub(r"[’']s$", "", words[-1])
    return " ".join(words)


def _close_or_open(text, pos, mark):
    """Distinguish a repeated paragraph opener from a straight closing quote."""
    prev, nxt = text[pos-1:pos], text[pos+1:pos+2]
    return (not prev or prev.isspace()) and bool(nxt and not nxt.isspace())


def quotation_groups(text):
    pieces, start, opening = [], None, ""
    for m in MARK.finditer(text):
        i, mark = m.start(), m.group()
        prev, nxt = text[max(0,i-1):i], text[i+1:i+2]
        if mark in "'’‘" and prev.isalnum() and nxt.isalnum():
            continue
        if start is None:
            if mark not in CLOSER or not nxt or (nxt.isspace() and mark not in '"“') or prev.isalnum():
                continue
            if mark in "'‘" and re.match(r"(?i)(?:tis|twas|em|cause|twill|ll|ve)\b",text[i+1:i+9]):
                continue
            start, opening = i, mark
        elif mark == opening and _close_or_open(text,i,mark) and BLOCK.search(text[max(start,i-20):i]):
            # A fresh opening at a paragraph break often continues an unclosed speech.
            stop = i
            while stop > start and text[stop-1].isspace():
                stop -= 1
            if stop > start+1:
                pieces.append((start+1,stop))
            start = i
        elif mark == CLOSER[opening]:
            if mark in "'’" and (nxt.isalnum() or (prev in "sS" and re.match(r"\s+[a-z]+", text[i+1:i+32]) and
                  not any(p.match(text[i+1:i+100]) for p in POST_TAGS) and prev and text[max(0,i-2):i-1].isalnum())):
                continue
            if i > start+1 and text[start+1:i].strip():
                pieces.append((start+1,i))
            start, opening = None, ""
    groups = []
    for span in pieces:
        can_join = False
        if groups:
            prev_end = groups[-1][-1][1]
            gap = text[prev_end+1:span[0]-1].strip()
            can_join = (0 < len(gap) <= 165 and not BLOCK.search(text[prev_end:span[0]]) and
                        TAG_BRIDGE.search(gap) and
                        (bool(re.search(r"[,;:—–-]$",gap)) or
                         any(p.match(gap) for p in POST_TAGS) or
                         bool(re.match(rf"^(?i:{VERB})\s+(?i:the|his|her|a|an)\b",gap))))
        if can_join:
            # Two independently tagged speakers can occur on one printed line.
            prior_name,_,_ = _tag([groups[-1][-1]],text,"",gap)
            right = BLOCK.split(text[span[1]+1:span[1]+150])[0]
            next_name,_,_ = _tag([span],text,"",right)
            if prior_name and next_name and norm(prior_name)!=norm(next_name):
                groups.append([span])
            else:
                groups[-1].append(span)
        else:
            groups.append([span])
    # Standalone bracketed notices are a distinct candidate type.
    brackets = [m.span(1) for m in SYSTEM.finditer(text)]
    if brackets:
        starts = [g[0][0] for g in groups]
        for s in brackets:
            j = bisect.bisect_right(starts,s[0]) - 1
            if j < 0 or s[0] >= groups[j][-1][1]:
                groups.append([s])
        groups.sort(key=lambda g:g[0])
    return groups


def _refs(text):
    found = []
    for m in NAMES.finditer(text):
        name = clean_name(m.group())
        if not name:
            continue
        # A capital at a sentence boundary by itself provides little evidence of a name.
        # Keep agency, direct address, multiword forms and standalone narrative mentions.
        if (len(name.split()) == 1 and (m.start()==0 or re.search(r'[.!?][“”"’\']?\s*$',text[max(0,m.start()-12):m.start()])) and
                not re.match(rf"\s*(?:[,:(]|(?i:{VERB})\b|(?:[a-z]+ed|was|had|has|is|stood|sat|came|went|saw|felt|knew|took|put|got|made|ran|gave)\b)",text[m.end():m.end()+32])):
            continue
        found.append((m.end(),name))
    return found


def _tag(group, text, left, right):
    fragments = [text[e+1:s-1] for (_,e),(s,_) in zip(group,group[1:])]
    for source, patterns in [(part,POST_TAGS) for part in fragments] + [(right,POST_TAGS),(left,PRE_TAGS)]:
        for p in patterns:
            m = p.search(source)
            if m:
                raw, verb = m.group("subject"), m.group("verb").casefold()
                if raw.casefold() in {"he","she","i","we","they"}:
                    return None,raw.casefold(),verb
                name = clean_name(raw)
                if name:
                    return name,None,verb
    return None,None,None


def _clip(s,n,tail=False):
    s = " ".join(s.split())
    return s[-n:] if tail else s[:n]


class Cast:
    def __init__(self,book,state):
        if state is not None and (state.get("book") != book or state.get("version") != 1):
            raise ValueError("Book ID or state format does not match the supplied chapter.")
        self.book = book
        self.people = {e["id"]:dict(e,aliases=list(e["aliases"])) for e in (state or {}).get("cast",[])}
        self.names, self.parts = {},defaultdict(set)
        self.suggestions = {(s["alias_id"],s["candidate_id"]):s for s in (state or {}).get("proposed_aliases",[])}
        for pid,row in self.people.items():
            for name in [row["name"],*row["aliases"]]:
                self.index(pid,name)
        self.counts = Counter((state or {}).get("counts",{}))
        self.recent = deque((state or {}).get("recent_ids",[]),maxlen=40)

    def index(self,pid,name):
        k = norm(name)
        self.names[k] = pid
        for word in k.split():
            if word not in BARE_TITLES:
                self.parts[word].add(pid)

    def mention(self,name,alias_of=None):
        k = norm(name)
        pid = self.names.get(k)
        if alias_of:
            owner = self.names.get(norm(alias_of))
            if owner and not pid:
                self.people[owner]["aliases"].append(name)
                self.index(owner,name)
                pid = owner
            elif owner and pid != owner and pid:
                self.suggest(pid,owner,"Explicit nickname language; both names already have IDs.")
        if pid is None:
            pid = "c_" + hashlib.sha256((self.book+"\0"+k).encode()).hexdigest()[:16]
            self.people[pid] = {"id":pid,"name":name,"aliases":[],"voice_default":"neutral"}
            words = [w for w in k.split() if w not in BARE_TITLES]
            for w in words:
                # Only propose links to surfaces that contain additional/different words.
                for other in self.parts.get(w,()):
                    other_name = norm(self.people[other]["name"])
                    if k != other_name and (len(k.split()) > 1 or len(other_name.split()) > 1):
                        self.suggest(pid,other,"Shared name component; identity unresolved.")
            self.index(pid,name)
        self.counts[pid] += 1
        self.recent.append(pid)
        return pid

    def suggest(self,a,b,reason):
        key = tuple(sorted([a,b]))
        if key not in self.suggestions:
            self.suggestions[key] = {"alias_id":key[0],"candidate_id":key[1],"reason":reason}

    def save(self):
        return {"version":1,"book":self.book,"cast":list(self.people.values()),
                "proposed_aliases":list(self.suggestions.values()),"counts":dict(self.counts),
                "recent_ids":list(self.recent)}


def analyze(text,book,state=None):
    """Process a single chapter. Offsets refer to its original UTF-8 bytes."""
    cast = Cast(book,state)
    offsets = [0]
    for c in text:
        offsets.append(offsets[-1]+len(c.encode("utf-8")))
    mentions = _refs(text)
    positions = [pos for pos,_ in mentions]
    alias_evidence = {m.end("alias"):clean_name(m.group("name")) for m in NICK.finditer(text)}
    cursor, quotes, history = 0,[],[]
    groups = quotation_groups(text)
    for i,group in enumerate(groups):
        a,b = group[0][0],group[-1][1]
        prev = groups[i-1][-1][1]+1 if i else 0
        following = groups[i+1][0][0]-1 if i+1 < len(groups) else len(text)
        left, right = text[max(prev,a-240):a-1], text[b+1:min(following,b+240)]
        left = BLOCK.split(left)[-1]
        right = BLOCK.split(right)[0]
        tag,pronoun,verb = _tag(group,text,left,right)
        horizon = max(b,min(following,b+1+len(right)))
        while cursor < len(mentions) and mentions[cursor][0] <= horizon:
            pos,name = mentions[cursor]
            cast.mention(name,alias_evidence.get(pos))
            cursor += 1
        tag_id = cast.names.get(norm(tag)) if tag else None
        if tag and not tag_id:
            tag_id = cast.mention(tag)
        excerpt = " ".join(text[s:e] for s,e in group)
        voc_pat = rf"^(?:[\s—-]*|(?i:oh|hey|dear|please)[ ,]+)({NAME})\s*[,!?:]|,\s*({NAME})\s*[.!?—]*$"
        voc = re.search(voc_pat,excerpt.strip())
        addressee = clean_name(next(g for g in voc.groups() if g)) if voc else None
        addressee_id = cast.names.get(norm(addressee)) if addressee else None
        if addressee and not addressee_id:
            addressee_id = cast.mention(addressee)
        if i and (a-prev > 550 or re.search(r"\n[ \t]*[*#=]{2,}",text[prev:a])):
            history = []
        prior = history[-2:]
        base_id,base_conf = tag_id,0.98 if tag_id else 0.
        if not base_id and len(prior)==2 and all(entry[0] for entry in prior) and prior[0][0] != prior[1][0]:
            between = text[prev:a-1]
            isolated = not between.strip() or any(
                (m := pattern.match(between)) and not between[m.end():].strip(" \t\r\n.,;!?")
                for pattern in POST_TAGS)
            if (prior[0][1] == "tag" or prior[1][1] == "tag") and isolated and not pronoun and prior[0][0] != addressee_id:
                base_id,base_conf = prior[0][0],0.72
        near = defaultdict(list)
        for idx in range(bisect.bisect_left(positions,a-900),cursor):
            pos,name = mentions[idx]
            pid = cast.names[norm(name)]
            region = "before" if pos<a else ("after" if pos>b else "inside")
            near[pid].append((min(abs(pos-a),abs(pos-b)),region))
        ranked_near = sorted(near,key=lambda pid:min(d + (65 if loc=="inside" else 0) for d,loc in near[pid]))
        choices = [tag_id,base_id,addressee_id,*ranked_near[:3],*(e[0] for e in reversed(history[-4:])),
                   *ranked_near,*reversed(cast.recent)]
        ids = list(dict.fromkeys(pid for pid in choices if pid))[:8]
        candidates = []
        for pid in ids:
            row = cast.people[pid]
            signals = []
            if pid==tag_id: signals.append("speaker of dialogue tag")
            if pid==addressee_id: signals.append("directly addressed")
            if pid==base_id and pid!=tag_id: signals.append("alternate turn")
            if pid in near:
                dist,loc = min(near[pid])
                signals += [f"mention {loc}", "very close" if dist<80 else "nearby" if dist<380 else "earlier scene"]
            if history and history[-1][0]==pid: signals.append("last speaker")
            if len(history)>1 and history[-2][0]==pid: signals.append("two turns ago")
            if cast.counts[pid] > 4: signals.append("recurring name")
            candidates.append({"id":pid,"name":row["name"],"aliases":list(row["aliases"]),
                               "features":", ".join(signals) or "recent character"})
        history.append((base_id,"tag" if tag_id else "inferred"))
        parts = [f"quote {_clip(excerpt,168)}",f"after {_clip(text[b+1:b+200],150)}",
                 f"before {_clip(text[max(0,a-330):a-1],220,True)}"]
        if tag or pronoun: parts.insert(0,f"tag {tag or pronoun} {verb}")
        if len(group)>1:
            parts.insert(1,"interruption "+_clip(text[group[0][1]+1:group[1][0]-1],140))
        kind = "system" if text[a-1:a]=="[" else "thought" if verb in THOUGHT else "speech"
        quotes.append({"spans":[[offsets[s],offsets[e]] for s,e in group],"candidates":candidates,
                       "context":" | ".join(parts),"baseline_id":base_id,"baseline_confidence":base_conf,"kind":kind})
    for pos,name in mentions[cursor:]:
        cast.mention(name,alias_evidence.get(pos))
    saved = cast.save()
    return {"quotes":quotes,"cast":saved["cast"],"proposed_aliases":saved["proposed_aliases"],"state":saved}


def analyze_book(text, book):
    """Split raw heading lines, carry prior cast, return book-relative byte offsets."""
    headings = [m.start() for m in HEADING.finditer(text)]
    if not headings:
        headings = [m.start() for m in ROMAN_HEADING.finditer(text)]
    bounds = sorted({0,*headings,len(text)})
    if len(bounds) <= 2:
        return analyze(text,book)
    quotes,state,byte_base = [],None,0
    for start,end in zip(bounds,bounds[1:]):
        chapter = text[start:end]
        out = analyze(chapter,book,state)
        for quote in out["quotes"]:
            quote["spans"] = [[s+byte_base,e+byte_base] for s,e in quote["spans"]]
            quotes.append(quote)
        state = out["state"]
        byte_base += len(chapter.encode())
    out["quotes"] = quotes
    return out
