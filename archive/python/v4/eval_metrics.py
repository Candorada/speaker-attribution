"""Strict, byte-exact scoring against reference-only speaker identities."""
from collections import Counter
from hashlib import sha256
import math
import unicodedata


KINDS = {"speech", "thought", "system"}
OMITTED = {"mention", "nonutterance", "non_utterance", "reject"}


def norm(name):
    if name is None:
        return None
    if not isinstance(name,str) or not name.strip():
        raise ValueError(f"Expected a nonempty speaker name or null, received {name!r}")
    return " ".join(unicodedata.normalize("NFC", name).casefold().split())


def alias_table(data):
    alias = {}
    for primary, names in data.get("aliases",data).items():
        if not isinstance(names,list):
            raise ValueError("An alias map must contain canonical names mapped to lists of known aliases")
        for variant in [primary,*names]:
            key, value = norm(variant), norm(primary)
            if key in alias and alias[key] != value:
                raise ValueError(f"Ambiguous evaluation alias {variant!r}")
            alias[key] = value
    return alias


def speaker_key(name,alias):
    key = norm(name)
    return alias.get(key,key)


def spans_key(row):
    return tuple(tuple(s) for s in row["spans"])


def validate_rows(rows,raw,is_ref):
    if not isinstance(rows,list):
        raise ValueError("Expected an array of utterance groups")
    seen = set()
    for r in rows:
        kind = r.get("kind")
        if kind not in KINDS and (is_ref or kind not in OMITTED):
            raise ValueError(f"Unexpected utterance kind {kind!r}")
        if "speaker" not in r and kind not in OMITTED:
            raise ValueError("Missing speaker field (use null for unknown)")
        norm(r.get("speaker"))
        start = 0
        if not r.get("spans"):
            raise ValueError("An utterance requires at least one source interval")
        for a,b in r["spans"]:
            if type(a) is not int or type(b) is not int or not start <= a < b <= len(raw):
                raise ValueError(f"Invalid source byte interval {(a,b)}")
            if not raw[a:b].decode("utf-8").strip():
                raise ValueError("An utterance cannot contain only whitespace")
            start = b
        key = spans_key(r)
        if key in seen and kind not in OMITTED:
            raise ValueError(f"Duplicate emitted group {key}")
        if kind not in OMITTED:
            seen.add(key)
        if not is_ref and kind not in OMITTED:
            prob = r.get("confidence")
            if isinstance(prob,bool) or not isinstance(prob,(float,int)) or not math.isfinite(prob) or not 0 <= prob <= 1:
                raise ValueError(f"Invalid confidence for {key}")


def check_source(chapter):
    raw = chapter["text"].encode("utf-8")
    if sha256(raw).hexdigest() != chapter["source_sha256"]:
        raise ValueError(f"Invalid reference SHA-256 for chapter {chapter['chapter']}")
    validate_rows(chapter["refs"],raw,True)
    return raw


def cand_names(row):
    if "candidates" not in row:
        return None
    names = []
    for c in row["candidates"]:
        name = c if isinstance(c,str) else c.get("name",c.get("speaker"))
        if name is not None:
            norm(name)
            names.append(name)
    return names


def empty():
    fields = ("reference known unresolved detected exact exact_known kind_correct named "
              "source_correct joint_correct source_wrong joint_wrong source_indeterminate joint_indeterminate "
              "named_unmatched overlap spurious abstained_on_known wrong_source_on_known wrong_kind_on_correct_source "
              "unknown_on_unresolved matched_unresolved candidate_evaluable candidate_hit resolved_event_correct")
    return {"counts":dict.fromkeys(fields.split(),0), "by_kind":{}, "by_type":{}, "kind_confusion":{}}


def compare(refs,preds,alias):
    m = empty()
    c = m["counts"]
    gold = {spans_key(r):r for r in refs}
    pred = {spans_key(r):r for r in preds if r["kind"] in KINDS}
    audits = {}
    for k,r in gold.items():
        p = pred.get(k)
        speaker = speaker_key(r["speaker"],alias)
        known = speaker is not None
        exact = p is not None
        named = exact and p["speaker"] is not None
        source_ok = bool(named and known and speaker_key(p["speaker"],alias)==speaker)
        kind_ok = bool(exact and p["kind"]==r["kind"])
        joint_ok = source_ok and kind_ok
        c["reference"] += 1
        c["known"] += known
        c["unresolved"] += not known
        c["exact"] += exact
        c["exact_known"] += exact and known
        c["matched_unresolved"] += exact and not known
        c["kind_correct"] += kind_ok
        c["source_correct"] += source_ok
        c["joint_correct"] += joint_ok
        c["unknown_on_unresolved"] += exact and not known and not named
        c["resolved_event_correct"] += joint_ok or (exact and not known and not named and kind_ok)
        c["abstained_on_known"] += exact and known and not named
        c["wrong_source_on_known"] += named and known and not source_ok
        c["wrong_kind_on_correct_source"] += source_ok and not kind_ok
        c["source_indeterminate"] += named and not known
        c["joint_indeterminate"] += named and not known and kind_ok
        names = cand_names(p) if exact and known else None
        hit = None if names is None else speaker in {speaker_key(n,alias) for n in names}
        c["candidate_evaluable"] += hit is not None
        c["candidate_hit"] += hit is True
        if exact:
            confusion = f"{r['kind']} -> {p['kind']}"
            m["kind_confusion"][confusion] = m["kind_confusion"].get(confusion,0)+1
            outcome = ("reference_identity_unresolved" if not known else "abstained" if not named
                       else "correct" if source_ok else "wrong_name")
            audits[k] = {"outcome":outcome,"correct_candidate_present":hit,"kind_correct":kind_ok,
                         "joint_correct":joint_ok if known else None}
        for field,label in (("by_kind",r["kind"]),("by_type",r.get("type","unspecified"))):
            group = m[field].setdefault(label,Counter())
            group.update({"reference":1,"known":known,"exact":exact,"named":named,"source_correct":source_ok,
                          "kind_correct":kind_ok,"joint_correct":joint_ok})
    for k,p in pred.items():
        named = p["speaker"] is not None
        c["detected"] += 1
        c["named"] += named
        if k not in gold:
            overlaps = any(a<d and b>x for a,b in k for spans in gold for x,d in spans)
            c["overlap" if overlaps else "spurious"] += 1
            c["named_unmatched"] += named
            audits[k] = {"outcome":"different_boundaries" if overlaps else "non_utterance"}
    c["source_wrong"] = c["named"] - c["source_correct"] - c["source_indeterminate"]
    c["joint_wrong"] = c["named"] - c["joint_correct"] - c["joint_indeterminate"]
    return m, audits


def accumulate(total,metric):
    for k,v in metric["counts"].items():
        total["counts"][k] += v
    for key in ("by_kind","by_type"):
        for label,group in metric[key].items():
            total[key].setdefault(label,Counter()).update(group)
    for label,v in metric["kind_confusion"].items():
        total["kind_confusion"][label] = total["kind_confusion"].get(label,0)+v


def rates(c):
    def ratio(a,b):
        return a/b if b else None
    return {
        "exact_precision":ratio(c["exact"],c["detected"]), "exact_recall":ratio(c["exact"],c["reference"]),
        "joint_accuracy_known":ratio(c["joint_correct"],c["known"]),
        "source_accuracy_known":ratio(c["source_correct"],c["known"]),
        "joint_precision_decidable":ratio(c["joint_correct"],c["named"]-c["joint_indeterminate"]),
        "joint_precision_lower_bound":ratio(c["joint_correct"],c["named"]),
        "strict_source_precision_decidable":ratio(c["source_correct"],c["named"]-c["source_indeterminate"]),
        "named_coverage":ratio(c["named"],c["detected"]),
        "candidate_recall_conditionally_reported":ratio(c["candidate_hit"],c["candidate_evaluable"]),
        "unknown_agreement_on_matched_unresolved":ratio(c["unknown_on_unresolved"],c["matched_unresolved"]),
        "joint_errors_per_100_named_min":ratio(100*c["joint_wrong"],c["named"]),
        "joint_errors_per_100_named_max":ratio(100*(c["joint_wrong"]+c["joint_indeterminate"]),c["named"]),
        "wrong_speaker_per_100_named_min":ratio(100*c["source_wrong"],c["named"]),
        "wrong_speaker_per_100_named_max":ratio(100*(c["source_wrong"]+c["source_indeterminate"]),c["named"]),
    }
