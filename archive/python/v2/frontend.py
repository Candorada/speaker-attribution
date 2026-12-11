"""Book-stable text-only candidates with paragraph, narrative subject, and turn evidence."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import re

import frontend as base


SIGNAL_NAMES = (
    "explicit_tag", "vocative", "baseline", "subject_before", "subject_after",
    "same_paragraph_before", "same_paragraph_after", "adjacent_paragraph_before",
    "adjacent_paragraph_after", "mention_in_quote", "nearest_before", "nearest_after",
    "scene_mentions", "chapter_mentions", "chapter_tagged", "previous_tag", "next_tag",
    "previous_second_tag", "next_second_tag", "odd_tag_distance", "even_tag_distance",
    "prior_addressee", "next_addressee", "same_paragraph_turn", "established_tag",
    "first_person_tag", "third_person_tag", "earlier_turns", "later_turns",
)

# Finite-verb cues for a named subject in the narration beside a quote. They are
# evidence for the ranker even when the subject is another participant or observer.
ACTION = re.compile(
    r"^\s+(?:(?:suddenly|slowly|quietly|briefly|then|also|immediately|again)\s+)?"
    r"(?:[a-z]+ed|[a-z]+ies|(?:walk|look|glance|turn|nod|smile|step|raise|lean|"
    r"sit|stand|shake|think|take|watch|reach|move|feel|see|hear|begin)s?|"
    r"stood|sat|shook|took|put|got|came|went|saw|felt|knew|gave|ran|rose|"
    r"threw|bent|began|held|heard|drew|set|had|has|was|is|seemed|grew|kept|"
    r"caught|brought|wore|broke|made|met|lay|led|left|stared|thought)\b", re.I
)
SPEECH_VERB = re.compile(r"^\s+(?:" + base.VERB + r")\b", re.I)
ROLE = (r"(?:[Kk]ing|[Qq]ueen|[Pp]rince|[Pp]rincess|[Cc]aptain|[Dd]octor|[Ii]nspector|"
        r"[Gg]eneral|[Cc]olonel|[Aa]dmiral|[Ll]ieutenant|[Jj]udge|[Dd]uchess|[Dd]uke|"
        r"[Mm]ayor|[Ss]ergeant|[Bb]utler|[Ll]andlord|[Ss]ervant|[Pp]rofessor|[Ss]heriff)")
POST_ROLE = re.compile(r"^[\s,;:—–-]*(?:" + base.VERB + r")\s+(?P<role>the\s+" + ROLE + r")\b", re.I)
PRE_ROLE = re.compile(r"\b(?P<role>the\s+" + ROLE + r")\s+(?:" + base.VERB + r")[,:;—–\s]*$", re.I)
SCENE_BREAK = re.compile(r"(?:\r?\n)[ \t]*[*#=]{3,}")


@lru_cache(maxsize=16384)
def surface_pattern(names):
    parts = [re.escape(n).replace(r"\ ", r"\s+").replace("'", "['’]").replace(r"\.", r"\.?") for n in names]
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)", re.I)


def context_piece(text, limit, tail=False):
    text = re.sub(r"\s+", " ", base.BLOCK.sub(" [paragraph] ", text)).strip()
    if len(text) <= limit:
        return text
    return text[-limit:].partition(" ")[-1] if tail else text[:limit].rpartition(" ")[0]


def char_groups(text, rows):
    if text.isascii():
        return [r["spans"] for r in rows]
    byte_starts = [0]
    for ch in text:
        byte_starts.append(byte_starts[-1] + len(ch.encode()))
    return [[[bisect_left(byte_starts, s), bisect_left(byte_starts, e)]
             for s, e in r["spans"]] for r in rows]


def analyze(text, book, state=None):
    """Derive a chapter's candidates from the chapter and accumulated book cast."""
    result = base.analyze(text, book, state)
    quotes = result["quotes"]
    if not quotes:
        return result
    cast = base.Cast(book, result["state"])
    groups = char_groups(text, quotes)
    starts = [g[0][0] for g in groups]
    ends = [g[-1][1] for g in groups]
    tags, vocatives, pronouns = [], [], []
    for i, (q, group) in enumerate(zip(quotes, groups)):
        left = text[max(ends[i-1]+1 if i else 0, starts[i]-280):starts[i]-1]
        right = text[ends[i]+1:min(starts[i+1]-1 if i+1<len(groups) else len(text), ends[i]+280)]
        left, right = base.BLOCK.split(left)[-1], base.BLOCK.split(right)[0]
        tag = next((c["id"] for c in q["candidates"] if "speaker of dialogue tag" in c["features"]), None)
        addressed = next((c["id"] for c in q["candidates"] if "directly addressed" in c["features"]), None)
        _, pronoun, _ = base._tag(group, text, left, right)
        if not tag and not pronoun:
            found = POST_ROLE.search(right) or PRE_ROLE.search(left)
            if found:
                # Leave the role as its own identity unless the text explicitly links it.
                role = " ".join(found.group("role").split())
                tag = cast.mention(role[0].upper() + role[1:])
        tags.append(tag)
        vocatives.append(addressed)
        pronouns.append(pronoun)
    paragraphs = [m.end() for m in base.BLOCK.finditer(text)]
    scene_marks = [m.start() for m in SCENE_BREAK.finditer(text)]
    mentions = []
    for end, name in base._refs(text):
        pid = cast.names.get(base.norm(name))
        if pid:
            suffix = text[end:end+64]
            is_subject = bool(ACTION.match(suffix) and not SPEECH_VERB.match(suffix))
            mentions.append((end, pid, is_subject))
    mention_ends = [item[0] for item in mentions]
    chapter_tags, chapter_mentions = Counter(tags), Counter(m[1] for m in mentions)

    for i, q in enumerate(quotes):
        s, e = starts[i], ends[i]
        previous_end = ends[i-1]+1 if i else 0
        following_start = starts[i+1]-1 if i+1 < len(quotes) else len(text)
        in_paragraph = bisect_right(paragraphs, s)
        after_paragraph = bisect_right(paragraphs, e)
        metrics = defaultdict(Counter)
        orig = {c["id"]: c for c in q["candidates"]}
        for cid in orig:
            metrics[cid]
        for cid, signal in [(tags[i], "explicit_tag"), (vocatives[i], "vocative"),
                            (q["baseline_id"], "baseline")]:
            if cid:
                metrics[cid][signal] = 1.
        close = mentions[bisect_left(mention_ends, s-1650):bisect_right(mention_ends, e+1400)]
        for pos, cid, is_subject in close:
            f = metrics[cid]
            f["scene_mentions"] += 1
            if s <= pos <= e:
                f["mention_in_quote"] = 1
                continue
            before = pos < s
            direction = "before" if before else "after"
            distance = s-pos if before else pos-e
            f["nearest_"+direction] = max(f["nearest_"+direction], 1/(1+distance/95))
            if not (previous_end <= pos <= following_start):
                continue
            para_delta = abs(bisect_right(paragraphs,pos) - (in_paragraph if before else after_paragraph))
            if para_delta <= 1:
                para_name = "same_paragraph_" if not para_delta else "adjacent_paragraph_"
                f[para_name+direction] = max(f[para_name+direction], 1/(1+distance/200))
                if is_subject:
                    f["subject_"+direction] = max(f["subject_"+direction], 1/(1+distance/240))

        anchors = []
        for j in range(max(0,i-8), min(len(quotes),i+9)):
            if j == i:
                continue
            delta = j-i
            if abs(starts[j]-s)>2800 or bisect_right(scene_marks,starts[j])!=bisect_right(scene_marks,s):
                continue
            other, addressed = tags[j], vocatives[j]
            if addressed and abs(delta)==1:
                metrics[addressed]["prior_addressee" if delta<0 else "next_addressee"] = 1.
            if other is None:
                continue
            f = metrics[other]
            if delta in (-2,-1,1,2):
                f[{-2:"previous_second_tag",-1:"previous_tag",1:"next_tag",2:"next_second_tag"}[delta]] = 1.
            parity = "even_tag_distance" if delta%2==0 else "odd_tag_distance"
            f[parity] = max(f[parity],1/abs(delta))
            f["earlier_turns" if delta<0 else "later_turns"] += 1/abs(delta)
            if in_paragraph==bisect_right(paragraphs,starts[j]):
                f["same_paragraph_turn"] = 1.
            if abs(delta)<=3:
                anchors.append(f"{delta:+d} {cast.people[other]['name']}")

        before_text = text[max(0,s-650):s-1]
        focus_text = text[s:e]
        after_text = text[e+1:e+480]
        passage = "before: " + context_piece(before_text,430,True) + " [SEP] quotation: "
        passage += context_piece(focus_text,240) + " [SEP] after: " + context_piece(after_text,300)
        if anchors:
            passage += " [SEP] tagged turns: " + " ; ".join(anchors)
        if pronouns[i]:
            passage += " [SEP] tag pronoun: " + pronouns[i]
        q["context"] = passage

        def priority(cid):
            f = metrics[cid]
            # Retain plausible alternatives across direct tags, actions and turns.
            return (110*f["explicit_tag"] + 85*f["baseline"] + 55*f["vocative"]
                    + 24*max(f["subject_before"], f["subject_after"])
                    + 13*max(f["prior_addressee"], f["next_addressee"])
                    + 12*max(f["nearest_before"], f["nearest_after"])
                    + 9*min(1,f["even_tag_distance"]+f["odd_tag_distance"])
                    + 5*min(1,(f["earlier_turns"]+f["later_turns"])/2)
                    + 5*min(1,f["scene_mentions"]/4) + 2*(cid in orig)
                    + 2*min(1,chapter_tags[cid]/3))

        selected = sorted(metrics, key=lambda cid: -priority(cid))[:8]
        candidates = []
        for cid in selected:
            f, person = metrics[cid], cast.people[cid]
            f["chapter_mentions"] = min(1, chapter_mentions[cid]/15)
            f["chapter_tagged"] = min(1, chapter_tags[cid]/5)
            f["established_tag"] = chapter_tags[cid] > int(tags[i]==cid)
            f["first_person_tag"] = pronouns[i] in ("i","we")
            f["third_person_tag"] = pronouns[i] in ("he","she","they")
            f["scene_mentions"] = min(1, f["scene_mentions"]/5)
            f["earlier_turns"] = min(1,f["earlier_turns"]/2)
            f["later_turns"] = min(1,f["later_turns"]/2)
            names = tuple(sorted(set([person["name"], *person["aliases"]]),key=lambda n:(-len(n),n)))
            spans = [list(m.span()) for m in surface_pattern(names).finditer(passage)]
            short_features = orig.get(cid,{}).get("features","nearby participant")
            if f["subject_before"] or f["subject_after"]:
                short_features += ", narrative action subject"
            candidates.append({"id":cid,"name":person["name"],"aliases":list(person["aliases"]),
                               "features":short_features,"mentions":spans,
                               "signals":[round(float(f[k]),4) for k in SIGNAL_NAMES]})
        q["candidates"] = candidates
    saved = cast.save()
    return {"quotes":quotes, "cast":saved["cast"], "proposed_aliases":saved["proposed_aliases"], "state":saved}


def analyze_book(text, book):
    """Run each inferred chapter with preceding book state and absolute byte ranges."""
    headings = [m.start() for m in base.HEADING.finditer(text)]
    if not headings:
        headings = [m.start() for m in base.ROMAN_HEADING.finditer(text)]
    bounds = sorted({0, *headings, len(text)})
    if len(bounds)<=2:
        return analyze(text, book)
    quotes, state, offset = [], None, 0
    for start, end in zip(bounds, bounds[1:]):
        chapter = text[start:end]
        out = analyze(chapter, book, state)
        for q in out["quotes"]:
            q["spans"] = [[s+offset,e+offset] for s,e in q["spans"]]
            quotes.append(q)
        state = out["state"]
        offset += len(chapter.encode())
    return {**out, "quotes":quotes}
