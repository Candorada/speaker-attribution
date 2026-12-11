"""Recover a quotation when a reporting clause explicitly names its speaker."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from frontend import NAME, POST_TAGS, PRE_TAGS, THOUGHT, clean_name, norm
from v4.extract import units


STRONG=set(("said says asked asks answered answers replied replies shouted whispered whispers exclaimed "
            "remarked murmured muttered demanded declared insisted yelled screamed responded repeated "
            "inquired enquired pleaded protested explained growled snapped told added adds "
            "announced hissed uttered warned called barked spoke continued thought thinks wondered mused reflected").split())
VERBS="|".join(sorted(STRONG,key=len,reverse=True))
TITLE_WORDS={"mr","mrs","ms","miss","dr","professor","captain","master","saint","ascended","awakened","sir","lady","lord","prince","princess"}
PRE_VERB=re.compile(rf"\b(?P<verb>{VERBS})\b(?P<manner>(?:\s+[a-z]+ly|\s+aloud|\s+again|"
    r"\s+(?:in|with)\s+[^:;.!?]{1,48}|\s+something\s+[a-z]+|,\s+(?:her|his|their)\s+voice\b[^:;.!?]{1,35})?)\s*[:,—–-]\s*$")
DIRECT=re.compile(rf"(?P<subject>{NAME})(?:\s+of\s+{NAME})?(?:\s+[a-z]+ly)?\s*$")
ACTION=re.compile(rf"(?P<subject>{NAME})(?:\s+of\s+{NAME})?\s+(?P<action>[a-z]+ed|spun|stood|turned|took|gave|sat|put|got|let|saw|looked)\b")
COORD=re.compile(r"\b(?:and|then)\s+(?:(?:then|finally|[a-z]+ly)\s+){0,3}$")
ABOUT=re.compile(r"^\s+(?:it|that|there|nothing|her|him|them|something|everything|anything|whether|how|why)\b",re.I)
AFTER_FINAL=re.compile(r"^\s*[,—–-]?\s*(?:$|[.!?…;,—–-]|to\b|with\b|as\b|in\b|before\b|after\b|while\b|and\b|[a-z]+ly\b|aloud\b|out\b)",re.I)


def names_match(left,right):
    if not left or not right:return False
    def bare(n):
        words=norm(n).split()
        while len(words)>1 and words[0] in TITLE_WORDS:words.pop(0)
        return " ".join(words)
    return bare(left)==bare(right)


def compound_before(segment,offset):
    endpoint=PRE_VERB.search(segment)
    if not endpoint:return None
    before=segment[:endpoint.start()]
    # A name may be introduced after an introductory adverbial. The name owning
    # the last action predicate remains the subject of its coordinated report.
    tail=re.split(r"[.!?;…]\s*|\n",before)[-1]
    named=DIRECT.search(tail)
    if not named:
        if not COORD.search(tail):return None
        actions=list(ACTION.finditer(tail))
        if not actions:return None
        named=actions[-1]
        if re.search(r"\b(?:he|she|they|who|which|until|because|while|although)\b",tail[named.end():],re.I):return None
        if re.search(r"(?:\band\s+|[\w][’']s\s*)$",tail[:named.start()]):return None
    name=clean_name(named["subject"])
    if not name or norm(name) in TITLE_WORDS:return None
    verb=endpoint["verb"]
    return name,"thought" if verb in THOUGHT else "speech",offset+len(before)-len(tail)+named.start(),offset+endpoint.end()


def parse(segment,leading,offset):
    if leading:
        compound=compound_before(segment,offset)
        if compound:return compound
    patterns=PRE_TAGS if leading else POST_TAGS
    for pattern in patterns:
        m=pattern.search(segment) if leading else pattern.match(segment)
        if not m:continue
        verb=m["verb"].lower()
        name=clean_name(m["subject"])
        if not name or norm(name) in TITLE_WORDS or verb not in STRONG:continue
        if not leading:
            tail=segment[m.end():]
            if ABOUT.match(tail) or not AFTER_FINAL.match(tail):continue
        return name,"thought" if verb in THOUGHT else "speech",offset+m.start(),offset+m.end()
    return None


def rule_matches(text):
    offsets=[0]
    for char in text:offsets.append(offsets[-1]+len(char.encode()))
    chars={b:i for i,b in enumerate(offsets)}
    out={}
    for u in units(text):
        quoted=u["style"] in ("single","double")
        if not quoted and u["style"]!="unquoted-cue":continue
        bounds=[(chars[a],chars[b]) for a,b in u["spans"]]
        start,end=bounds[0][0]-int(quoted),bounds[-1][1]+int(quoted)
        if quoted and (start<0 or end>len(text) or text[end-1] not in '"“”\'‘’'):continue
        pre_start=text.rfind("\n",0,start)+1
        left=text[pre_start:start]
        if not left.strip():
            earlier=text[:pre_start].rstrip()
            last=earlier.rfind("\n")+1
            left=earlier[last:]
            pre_start=last
            if not left.endswith(":"):left=""
        right_end=text.find("\n",end)
        if right_end<0:right_end=len(text)
        after=text[end:right_end]
        evidence=[parse(left,True,pre_start)]
        if quoted:evidence.append(parse(after,False,end))
        for (_,prev),(nxt,_) in zip(bounds,bounds[1:]):
            evidence.append(parse(text[prev+1:nxt-1],False,prev+1))
        found=[x for x in evidence if x]
        if not found:continue
        name,kind,a,b=found[0]
        if any(not names_match(name,n) or kind!=k for n,k,_,_ in found[1:]):continue
        spans=tuple(map(tuple,u["spans"]))
        out[spans]=dict(i=u["i"],spans=u["spans"],speaker=name,kind=kind,
                        tag_spans=[[offsets[a],offsets[b]]])
    return out


def apply(text,rows):
    """Return original decisions plus exact-boundary, unambiguous named-clause overrides."""
    out={tuple(map(tuple,r["spans"])):dict(r) for r in rows}
    raw=text.encode("utf-8")
    matches=rule_matches(text)
    supporting=[(s,r["speaker"],out[s]["speaker"]) for s,r in matches.items()
                if s in out and out[s].get("kind")==r["kind"] and names_match(out[s].get("speaker"),r["speaker"])]
    for spans,rule in matches.items():
        old=out.get(spans,{})
        if old.get("kind")=="system":continue
        if old.get("kind")==rule["kind"] and names_match(old.get("speaker"),rule["speaker"]):continue
        if old.get("kind")==rule["kind"] and old.get("speaker"):
            # A text may alternate a title, alias, or personal name for one
            # person. Look for an addressee, an object or a separate named
            # reporting clause before changing a competing known identity.
            previous=re.escape(old["speaker"])
            body=" ".join(raw[a:b].decode() for a,b in spans)
            clause=" ".join(raw[a:b].decode() for a,b in rule["tag_spans"])
            vocative=re.search(r"(?:^|[,!?]\s*)"+previous+r"\s*[,!?]|,\s*"+previous+r"[.!?…]*$",body,re.I)
            object_name=re.search(r"\b"+previous+r"\b",clause,re.I)
            another_tag=any(s!=spans and names_match(n,rule["speaker"]) for s,n,_ in supporting)
            if not (vocative or object_name or another_tag):continue
        conventional=next((speaker for s,n,speaker in supporting if s!=spans and names_match(n,rule["speaker"])),None)
        if conventional:
            rule={**rule,"speaker":conventional}
        if not old and any(a<d and b>c for a,b in spans for others,r in out.items()
                           if r["kind"]!="mention" for c,d in others):continue
        basis="Boolean match to an explicit named reporting clause. The score denotes rule activation."
        out[spans]=dict(**rule,confidence=1.0,unknown_probability=None,confidence_basis=basis,
                        evidence="Explicit named reporting clause",candidates=[dict(name=rule["speaker"],evidence="Explicit named reporting clause")])
    return [out[k] for k in sorted(out)]


def run(sources,predictions,output):
    if output.resolve() in {sources.resolve(),predictions.resolve()}:raise ValueError("Output must be a new path")
    output.parent.mkdir(exist_ok=True,parents=True)
    n=changed=eligible=0
    with sources.open("rb") as src,predictions.open("rb") as preds,output.open("wb") as target:
        for raw,pr in zip(src,preds,strict=True):
            doc=json.loads(raw);before=json.loads(pr)
            if (doc["chapter"],sha256(doc["text"].encode()).hexdigest())!=(before["chapter"],before["source_sha256"]):
                raise ValueError("Source or chapter order differs")
            matches=rule_matches(doc["text"]);eligible+=len(matches)
            rows=apply(doc["text"],before["rows"])
            changed+=sum(r.get("evidence")=="Explicit named reporting clause" for r in rows)
            before["rows"]=[r for r in rows if r["kind"]!="mention"]
            n+=1
            target.write((json.dumps(before,ensure_ascii=False)+"\n").encode())
    digest=lambda p:sha256(p.read_bytes()).hexdigest()
    receipt=dict(model="Explicit name guard",rule_sha256=digest(Path(__file__)),input_sha256=digest(sources),
                 predictions_sha256=digest(predictions),output_sha256=digest(output),chapters=n,eligible=eligible,changed=changed)
    output.with_suffix(".receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:receipt[k] for k in ("chapters","eligible","changed")}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("sources","predictions","output"):cli.add_argument(name,type=Path)
    a=cli.parse_args();run(a.sources,a.predictions,a.output)
