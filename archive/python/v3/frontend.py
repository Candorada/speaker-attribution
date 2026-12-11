"""Quote-centered raw prose and paragraph-level focalization evidence for speaker ranking."""
from bisect import bisect_right
from collections import Counter
import math
import re

import frontend as base
from v2 import frontend as v2

SCENE_SIGNALS = (
    "scene_subject", "scene_perceiver", "pronoun_chain", "possessive_chain",
    "viewpoint_margin", "pronoun_tag_link", "focus_last_paragraph", "viewpoint_share",
)
FRAME_SIGNALS = (
    "single_quote", "double_quote", "minority_delimiter", "paragraph_opens_quote",
    "paragraph_ends_quote", "embedded_phrase", "mention_framing", "first_person_quote",
    "thought_framing", "speech_framing", "question_or_exclamation", "short_phrase",
)
SIGNAL_NAMES = v2.SIGNAL_NAMES + SCENE_SIGNALS + FRAME_SIGNALS
PERCEPTION = re.compile(
    r"^\s+(?:(?:had|has|was|could|can|would|did|will|suddenly|now|then|still|"
    r"already|immediately|just|quietly|briefly|again|finally|only|barely|even)\s+){0,3}"
    r"(?:saw|see[sn]?|seeing|heard|hear(?:s|ing)?|felt|feel(?:s|ing)?|notice[ds]?|"
    r"watch(?:ed|es|ing)?|look(?:ed|s|ing)?|glanc(?:e[ds]?|ing)|star(?:e[ds]?|ing)|"
    r"listen(?:ed|s|ing)?|sense[ds]?|realiz(?:e[ds]?|ing)|realis(?:e[ds]?|ing)|"
    r"recogniz(?:e[ds]?|ing)|understood|understands?|knew|knows?|thought|thinks?|"
    r"wonder(?:ed|s|ing)?|remember(?:ed|s|ing)?|consider(?:ed|s|ing)?|"
    r"reflect(?:ed|s|ing)?|assum(?:e[ds]?|ing)|imagin(?:e[ds]?|ing)|"
    r"suspect(?:ed|s|ing)?|discover(?:ed|s|ing)?|believ(?:e[ds]?|ing))\b", re.I)
PRONOUN = re.compile(r"\b(?:he|she|they|his|her|their)\b", re.I)
SCENE_MARK = re.compile(r"(?m)^[ \t]*(?:(?:[*#=][ \t]*){3,}|(?:-[ \t]*){4,}|(?:chapter|book|part)\s+[\divxlcdm]+\b[^\n]*)$", re.I)
FIRST = re.compile(r"\b(?:I|me|my|mine|myself|we|us|our|ours|ourselves)\b", re.I)
MENTION_FRAME = re.compile(r"\b(?:called|named|word|words|phrase|term|expression|entitled|nickname|label|meaning|caption|read|sign|described as|known as)\W*(?:(?:it|the|this|that|as|him|her|them)\W*)?$", re.I)
THOUGHT_FRAME = re.compile(r"\b(?:thought|wondered|mused|reflected|thinking|wondering|to (?:himself|herself|myself|themselves)|in (?:his|her|my|their) (?:head|mind))\b", re.I)
SPEECH_FRAME = re.compile(r"\b(?:" + base.VERB + r")\b", re.I)
TITLE_CLASS = {"mr": "he", "sir": "he", "lord": "he", "king": "he", "prince": "he",
               "mrs": "she", "miss": "she", "ms": "she", "lady": "she", "queen": "she", "princess": "she"}


def style(mark):
    if mark in ("'", "‘", "’"):
        return "single"
    if mark in ('"', "“", "”"):
        return "double"
    return "bracket"


def quote_frame(text, group, last_end, next_start, styles):
    s, e = group[0][0], group[-1][1]
    mark = style(text[s - 1:s])
    # Stop at an adjoining quote, so its reporting clause does not label this one.
    left = base.BLOCK.split(text[max(last_end, s - 180):s - 1])[-1]
    right = base.BLOCK.split(text[e + 1:min(next_start, e + 180)])[0]
    excerpt = " ".join(text[a:b] for a, b in group)
    words = re.findall(r"\b\w+\b", excerpt)
    target_clause = " ".join(text[b + 1:c - 1] for (_, b), (c, _) in zip(group, group[1:]))
    name, pronoun, verb = base._tag(group, text, left, right)
    quote_left = not left.strip()
    quote_right = not right.strip()
    short = len(words) <= 5
    mentioned = bool(MENTION_FRAME.search(left))
    first = bool(FIRST.search(excerpt))
    sentence_end = bool(re.search(r"[.!?…][\s'’”]*$", excerpt))
    embedded = bool(short and not sentence_end and left.strip() and
                    (re.match(r"\s*[a-z]", right) or mentioned) and not verb)
    # Punctuation constrains the adjacent narration. A prior sentence may discuss another speaker.
    before_clause = re.split(r"[.!?]", left)[-1][-85:]
    after_clause = re.split(r"[.!?]", right)[0][:85]
    frame = " ".join((before_clause, target_clause, after_clause))
    thought = verb in base.THOUGHT or bool(THOUGHT_FRAME.search(frame))
    speech = any(v.group().lower() not in base.THOUGHT for v in SPEECH_FRAME.finditer(frame))
    minority = 1 - styles[mark] / max(1, styles.total())
    values = (mark == "single", mark == "double", minority, quote_left, quote_right,
              embedded, mentioned, first, thought, speech, bool(re.search(r"[!?]", excerpt)), short)
    return dict(zip(FRAME_SIGNALS, map(float, values))), pronoun


def narration_only(text, groups):
    chars = list(text)
    for group in groups:
        for s, e in group:
            for i in range(s - 1, min(len(text), e + 1)):
                if chars[i] not in "\r\n":
                    chars[i] = " "
    return "".join(chars)


def narrative_events(text, groups, cast):
    narrative = narration_only(text, groups)
    events = []
    # Names come from the raw cast. A new named observer can enter even if the
    # generic name extractor missed its predicate. No reader-supplied aliases.
    for m in base.NAMES.finditer(narrative):
        name = base.clean_name(m.group())
        if not name:
            continue
        trail = narrative[m.end():m.end() + 85]
        perception = bool(PERCEPTION.match(trail))
        subject = perception or bool(v2.ACTION.match(trail) or v2.SPEECH_VERB.match(trail))
        cid = cast.names.get(base.norm(name))
        if not cid and perception:
            cid = cast.mention(name)
        if cid:
            events.append((m.end(), "name", cid, subject, perception))
    for m in PRONOUN.finditer(narrative):
        word = m.group().lower()
        subject = word in ("he", "she", "they")
        trail = narrative[m.end():m.end() + 70]
        if word == "her" and not re.match(r"\s+[a-z][a-z-]+", trail):
            continue
        events.append((m.end(), "pronoun", word, subject, bool(PERCEPTION.match(trail))))
    events.extend((m.start(), "reset", "", False, False) for m in SCENE_MARK.finditer(text))
    events.sort(key=lambda t: t[0])
    return events


class Viewpoint:
    """Track competing named participants in narration up to the target opener."""
    def __init__(self, paragraphs, people):
        self.paragraphs = paragraphs
        self.title_class = {cid: TITLE_CLASS.get(base.norm(person["name"]).split()[0])
                            for cid, person in people.items()}
        self.entries = {}
        self.position = self.paragraph = 0

    def advance(self, position):
        paragraph = bisect_right(self.paragraphs, position)
        decay = math.exp(-(position - self.position) / 1400 - (paragraph - self.paragraph) / 4.5)
        for cid, values in list(self.entries.items()):
            for k in range(4):
                values[k] *= decay
            if max(values[:4]) < .025:
                del self.entries[cid]
        self.position, self.paragraph = position, paragraph

    @staticmethod
    def salience(values):
        subject, perceiver, chain, possessive = values[:4]
        return .72 * subject + 1.05 * perceiver + .48 * chain + .22 * possessive

    def distribution(self, pronoun=None):
        def agreement(cid):
            known = self.title_class.get(cid)
            return .16 if known and pronoun in ("he", "she") and known != pronoun else 1.
        weights = {cid: agreement(cid) * self.salience(v) ** 2 for cid, v in self.entries.items()}
        total = sum(weights.values())
        return {k: v / total for k, v in weights.items()} if total else {}

    def observe(self, event):
        position, kind, value, subject, perception = event
        self.advance(position)
        if kind == "reset":
            self.entries.clear()
        elif kind == "name":
            scores = self.entries.setdefault(value, [0., 0., 0., 0., self.paragraph])
            scores[0] = min(2.2, scores[0] + (1.0 if subject else .19))
            scores[1] = min(2.5, scores[1] + float(perception))
            if subject:
                scores[4] = self.paragraph
        else:
            pronoun = {"her": "she", "his": "he", "their": "they"}.get(value, value)
            distribution = self.distribution(pronoun)
            for cid, probability in distribution.items():
                scores = self.entries[cid]
                k = 2 if subject else 3
                # A pronoun extends an established chain weakly when there are rival antecedents.
                scores[k] = min(1.7, scores[k] + .55 * probability ** 1.5)
                scores[1] = min(2.5, scores[1] + .5 * perception * probability ** 1.5)

    def signals(self, tag_pronoun):
        share = self.distribution()
        linked = self.distribution(tag_pronoun) if tag_pronoun in ("he", "she", "they") else {}
        ranked = sorted(share, key=share.get, reverse=True)
        margin = share[ranked[0]] - (share[ranked[1]] if len(ranked) > 1 else 0.) if ranked else 0.
        result = {}
        for cid, v in self.entries.items():
            support = min(1., self.salience(v))
            result[cid] = [*(min(1., value / 1.5) for value in v[:4]),
                           margin * support if cid == ranked[0] else 0., linked.get(cid, 0.) * support,
                           float(self.paragraph - v[4] <= 1) * min(1., v[0]), share[cid] * support]
        return result, ranked[0] if ranked and self.salience(self.entries[ranked[0]]) >= .48 else None


def analyze(text, book, state=None):
    out = v2.analyze(text, book, state)
    quotes = out["quotes"]
    if not quotes:
        return out
    groups = v2.char_groups(text, quotes)
    cast = base.Cast(book, out["state"])
    events = narrative_events(text, groups, cast)
    paragraphs = [m.end() for m in base.BLOCK.finditer(text)]
    tracker = Viewpoint(paragraphs, cast.people)
    styles = Counter(style(text[g[0][0] - 1:g[0][0]]) for g in groups)
    cursor = 0
    for i, (q, g) in enumerate(zip(quotes, groups)):
        s, e = g[0][0], g[-1][1]
        while cursor < len(events) and events[cursor][0] <= s - 1:
            tracker.observe(events[cursor])
            cursor += 1
        tracker.advance(s - 1)
        frame, pronoun = quote_frame(text, g, groups[i - 1][-1][1] + 1 if i else 0,
                                    groups[i + 1][0][0] - 1 if i + 1 < len(groups) else len(text), styles)
        scene, focus = tracker.signals(pronoun)
        candidates = q["candidates"]
        if focus and focus not in {c["id"] for c in candidates}:
            person = cast.people[focus]
            new = dict(id=focus, name=person["name"], aliases=list(person["aliases"]),
                       features="earlier narrative participant", signals=[0.] * len(v2.SIGNAL_NAMES))
            candidates[7:] = [new]
        q["discourse"] = {"delimiter": style(text[s - 1:s]), "viewpoint_candidate": focus,
                          "frame": {k: round(v, 4) for k, v in frame.items()}}
        # Keep the actual target delimiters in the encoder text, including the
        # inner narration of interrupted groups. Metadata does not replace prose.
        original = q["context"]
        left_text = v2.context_piece(text[max(0, s - 650):s - 1], 380, True)
        target_text = v2.context_piece(text[s - 1:e + 1], 250)
        if len(" ".join(text[s-1:e+1].split())) > 250:
            target_text += " …" + text[e:e+1]
        right_text = v2.context_piece(text[e + 1:e + 481], 280)
        context = "before: " + left_text + " [SEP] quotation: " + target_text + " [SEP] after: " + right_text
        for anchor in (" [SEP] tagged turns: ", " [SEP] tag pronoun: "):
            if anchor in original:
                context += anchor + original.split(anchor, 1)[1].split(" [SEP] ", 1)[0]
        q["context"] = context
        for c in candidates:
            vals = scene.get(c["id"], [0.] * len(SCENE_SIGNALS))
            c["signals"] += [round(v, 4) for v in (*vals, *frame.values())]
            if vals[1] >= .25:
                c["features"] += ", narrative perceiver"
            if vals[2] >= .25 or vals[3] >= .25:
                c["features"] += ", narration pronoun continuity"
            names = tuple(sorted(set([c["name"], *c["aliases"]]), key=lambda n: (-len(n), n)))
            c["mentions"] = [list(m.span()) for m in v2.surface_pattern(names).finditer(context)]
    saved = cast.save()
    return dict(quotes=quotes, cast=saved["cast"], proposed_aliases=saved["proposed_aliases"], state=saved)


def analyze_book(text, book):
    headings = [m.start() for m in base.HEADING.finditer(text)]
    if not headings:
        headings = [m.start() for m in base.ROMAN_HEADING.finditer(text)]
    bounds = sorted({0, *headings, len(text)})
    if len(bounds) <= 2:
        return analyze(text, book)
    quotes, state, offset = [], None, 0
    for start, end in zip(bounds, bounds[1:]):
        chapter = text[start:end]
        out = analyze(chapter, book, state)
        for q in out["quotes"]:
            q["spans"] = [[s + offset, e + offset] for s, e in q["spans"]]
            quotes.append(q)
        state = out["state"]
        offset += len(chapter.encode())
    return {**out, "quotes": quotes}
