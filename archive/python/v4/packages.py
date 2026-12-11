"""Export collision-checked, self-contained raw and annotated chapter readers."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile

from review.render import render
from frontend import Cast as BookCast, NICK, clean_name
from v4.eval_metrics import KINDS, norm, spans_key


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=".tmp",delete=False) as f:
        temp = Path(f.name)
        try:
            f.write((json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode())
        except Exception:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


class Cast(BookCast):
    def __init__(self,book,state,text):
        super().__init__(book,state)
        # Only the source and each engine's own output can affect this registry.
        for match in NICK.finditer(text):
            name, alias = clean_name(match["name"]), clean_name(match["alias"])
            if name and alias:
                self.mention(name)
                self.mention(alias,alias_of=name)

    def add(self,name):
        if name is None:
            return None
        return self.mention(name)


def make_raw(chapter, pred_chapters, models, selected, split, roster_state=None):
    book, n = chapter.get("book","book"), chapter["chapter"]
    title = chapter.get("title") or f"Chapter {n}"
    cast,groups = Cast(book,roster_state,chapter["text"]),{}
    native = {}
    for model_key in [selected,*(k for k in pred_chapters if k!=selected)]:
        block = pred_chapters[model_key]
        native[model_key] = {k:block[k] for k in ("cast","proposed_aliases","seconds","model",
                            "model_sha256","freeze_sha256","preceding_source_sha256s") if k in block}
        for person in block.get("cast",[]):
            cast.add(person["name"])
            for a in person.get("aliases",[]):
                cast.mention(a,alias_of=person["name"])
        origin = {p["id"]:p["name"] for p in block.get("cast",[]) if p.get("id")}
        for pair in block.get("proposed_aliases",[]):
            a,b = (origin.get(pair.get(k)) for k in ("alias_id","candidate_id"))
            if a and b:
                cast.suggest(cast.add(a),cast.add(b),pair.get("reason","Model suggestion"))
        for row in block["rows"]:
            if row["kind"] not in KINDS:
                continue
            k = spans_key(row)
            q = groups.setdefault(k,dict(spans=row["spans"],kind=row["kind"],predictions={}))
            if selected==model_key:
                q["kind"] = row["kind"]
            candidates = []
            for c in row.get("candidates",[]):
                c = {"name":c} if isinstance(c,str) else c
                name = c.get("name",c.get("speaker"))
                if name:
                    candidates.append(dict(id=cast.add(name),name=name,probability=c.get("probability"),evidence=c.get("evidence")))
            q["predictions"][model_key] = dict(speaker_id=cast.add(row["speaker"]),
                native_speaker_id=row.get("speaker_id"), speaker=row["speaker"], confidence=row["confidence"],
                unknown_probability=row.get("unknown_probability"),kind=row["kind"], candidates=candidates,
                evidence=row.get("evidence"),tag_spans=row.get("tag_spans",[]),
                confidence_basis=row.get("confidence_basis") or models[model_key].get("confidence_basis") or "Model-reported score; calibration unverified.")
        if model_key == selected:
            # Alternate runs may add names to the comparison UI, but cannot influence
            # the selected deployment's continuing roster or its measured alias decisions.
            cast.selected_state = deepcopy(cast.save())
    result = dict(format="speaker-review",version=1,book=book,title=f"{title} · Raw predictions",split=split,
        default_model=selected, source=dict(text=chapter["text"],sha256=chapter["source_sha256"],
        span_unit="utf8-bytes-half-open",chapter_number=n),models=models,native_model_metadata=native,
        cast=list(cast.people.values()),proposed_aliases=list(cast.suggestions.values()),
        primary_cast=cast.selected_state["cast"],primary_proposed_aliases=cast.selected_state["proposed_aliases"],
        quotes=[dict(id=f"q{i}",**groups[k]) for i,k in enumerate(sorted(groups),1)],reviews={},gold_status="unlabeled")
    return result,cast


def make_reviewed(raw,cast,refs,audits,provenance):
    out = deepcopy(raw)
    out.update(title=raw["title"].removesuffix(" · Raw predictions")+" · Reviewed comparison",
        review_complete=False,gold_status="ai_adjudicated",reference_provenance=provenance)
    by_span = {spans_key(r):dict(r,speaker_id=cast.add(r["speaker"]),origin=provenance) for r in refs}
    out["gold_quotes"] = list(by_span.values())
    out["cast"] = list(cast.people.values())
    for q in out["quotes"]:
        k = spans_key(q)
        q["audit"] = {v:by_key[k] for v,by_key in audits.items() if k in by_key}
        pred = q["predictions"].get(out["default_model"])
        ref = by_span.get(k)
        if ref is None:
            rec = dict(status="false_detection",speaker_id=None,kind=q["kind"],type="unspecified",notes="No exact reference group.")
        else:
            q["gold"] = dict(ref)
            score = q["audit"].get(out["default_model"],{})
            confirmed = score.get("joint_correct") or (ref["speaker"] is None and pred and
                pred["speaker_id"] is None and score.get("kind_correct"))
            status = "confirmed" if confirmed else "corrected"
            rec = dict(status=status,speaker_id=ref["speaker_id"],kind=ref["kind"],type=ref.get("type","unspecified"),notes=ref.get("notes",""))
        out["reviews"][q["id"]] = dict(**rec,origin="AI editorial audit",reviewed_against=out["default_model"])
    return out


def alias_audit(rosters, aliases):
    """Assess explicit distinct-name links in the deployed primary roster only."""
    links, proposals = set(), set()
    for book,state in rosters.items():
        for person in state["cast"]:
            for other in person["aliases"]:
                a,b = sorted((norm(person["name"]),norm(other)))
                if a!=b:
                    links.add((book,a,b))
        for pair in state["proposed_aliases"]:
            proposals.add((book,pair["alias_id"],pair["candidate_id"]))
    judged = [(aliases[a],aliases[b]) for _,a,b in links if a in aliases and b in aliases]
    return dict(explicit_distinct_alias_links=len(links),confirmed_false_alias_merges=sum(a!=b for a,b in judged),
        confirmed_same_identity_links=sum(a==b for a,b in judged),unadjudicable_alias_links=len(links)-len(judged),
        distinct_suggestions=len(proposals))


def emit(pack,stem):
    json_file = stem.with_name(stem.name+".speaker-review.json")
    html_file = stem.with_suffix(".html")
    write_json(json_file,pack)
    render(json_file,html_file)
    # Older packages always contained neural probabilities. Some new readers return
    # ordinal self-ratings instead. Preserve the original reader and label these scores.
    html = html_file.read_text(encoding="utf-8").replace(
        "function reason(p,key){","function reason(p,key){\n if(p?.confidence_basis)return [p.evidence,p.confidence_basis].filter(Boolean).join(' · ');",1)
    html = html.replace("shownReview(q)?.kind||q.kind||'speech'",
                        "shownReview(q)?.kind||score(q,activeModel)?.kind||q.kind||'speech'",1)
    html = html.replace('<option value="changed">Changed speaker</option>',
        '<option value="changed">Models disagree on speaker</option><option value="corrected_name">Saved speaker changed</option>'
        '<option value="speech">Speech</option><option value="thought">Thoughts</option><option value="system">System events</option>',1)
    html = html.replace("if(f==='unknown')return p&&p.speaker_id==null;",
        """const overlay=shownReview(q);
 if(f==='corrected_name')return !!p&&r&&pkg.reviews[q.id].status!=='false_detection'&&pkg.reviews[q.id].speaker_id!==p.speaker_id;
 if(f==='unknown')return overlay?overlay.status!=='false_detection'&&overlay.speaker_id==null:p&&p.speaker_id==null;
 if(['speech','thought','system'].includes(f))return overlay?overlay.status!=='false_detection'&&overlay.kind===f:p?.kind===f;""",1)
    html = html.replace("const kind=r?.kind||q.kind||'speech';","const kind=r?.kind||p?.kind||q.kind||'speech';",1)
    html = html.replace("kind===selected.kind?","kind===(p.kind||selected.kind)?",1)
    html = html.replace("if(f==='open')return !r&&!q.reference;",
        "if(q.reference&&!$('overlay').checked&&f!=='missed')return false;\n if(f==='open')return !r&&!q.reference;",1)
    html = html.replace("for(const q of groups)for(const [a,b] of q.spans){if(b<=left||a>=right)continue;",
        "for(const q of groups)for(const [a,b] of q.spans){if((q.reference&&!$('overlay').checked&&$('filter').value!=='missed')||b<=left||a>=right)continue;",1)
    html = html.replace("$('overlay').checked=!$('overlay').checked;return;}renderPage();inspect(selected);",
        "$('overlay').checked=!$('overlay').checked;return;}if(selected?.reference&&!$('overlay').checked&&$('filter').value!=='missed')selected=null;renderPage();inspect(selected);",1)
    html_file.write_text(html,encoding="utf-8")
