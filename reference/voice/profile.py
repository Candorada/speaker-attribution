"""Apply textual evidence as it becomes available while reading consecutive chapters."""
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256

from reference.voice.roles import evidence as description_evidence

FORMAT = "book-voice-state/v1"
FORMS = ("female", "male", "nonbinary")
PROBABLE_LINKS = {"learned-literary-coreference","learned-discourse-coreference"}


@lru_cache(maxsize=1)
def name_model():
    from reference.voice.name_model import NameVoiceModel
    return NameVoiceModel()


def start_state():
    return {"counts": {}, "declared": {}, "they": False}


def observe(person,event,chapter):
    form=event["form"]
    if form=="they":
        person["they"]=True
    elif form in FORMS:
        counts=person["counts"]
        counts[form]=counts.get(form,0)+1
        if event["reason"] in ("self-pronouns","self-declared-pronouns","declared-pronouns"):
            declared=person["declared"]
            declared[form]=declared.get(form,0)+1
    else:
        raise ValueError(f"Unknown textual evidence form {form}")
    person.setdefault("latest",{})[form]=dict(chapter=chapter,start=event["start"],end=event["end"],
                                                reason=event["reason"],form=form)


def choose(person,hint=None):
    known=person["declared"] or person["counts"]
    latest=person.get("latest",{})
    ranked=sorted(known,key=known.get,reverse=True)
    if len(known)==1 or (not person["declared"] and len(ranked)>1 and known[ranked[0]]>=3*sum(known[f] for f in ranked[1:])):
        form=ranked[0]
        voice=form if form in ("male","female") else ("male" if person["they"] else "neutral")
        basis="they-default" if form=="nonbinary" and person["they"] else "text"
        return dict(voice_default=voice,gender_hint=form,voice_basis=basis,voice_provisional=basis=="they-default",
                    voice_evidence=latest.get(form))
    if len(known)>1:
        return dict(voice_default="neutral",gender_hint=None,voice_basis="conflicting-text",voice_provisional=True,
                    voice_evidence=None)
    if person["they"]:
        return dict(voice_default="male",gender_hint=None,voice_basis="they-default",voice_provisional=True,
                    voice_evidence=latest.get("they"))
    if hint and hint["voice"] in ("male","female"):
        return dict(voice_default=hint["voice"],gender_hint=None,voice_basis=hint["source"],voice_provisional=True,
                    voice_evidence=None)
    return dict(voice_default="neutral",gender_hint=None,voice_basis="unresolved",voice_provisional=True,voice_evidence=None)


def eligible_people(p,quotes):
    from reference.voice.coreference import VERBS,PERCEPTION
    actions=VERBS | PERCEPTION | set("spoke cried told felt thought grinned stared glared".split())
    people={q["speaker_id"] for q in quotes if q.get("speaker_id") and q.get("kind") in ("speech","thought")}
    people.update(owner for a,b,owner in p.mentions if b<len(p.word) and p.original[a][:1].isupper()
                  and not p.masked[b] and p.word[b] in actions)
    return people


def apply_voice(doc,result,previous=None,*,use_names=False,chapter_review=False):
    """Use evidence through each line for streaming, or the whole current chapter for review."""
    from reference.voice.coreference import Passage,evidence as pronoun_evidence
    from reference.voice import literary_voices
    chapter=doc.get("chapter",doc.get("number"))
    text=doc["text"];raw=text.encode();book=doc["book"]
    digest=sha256(raw).hexdigest()
    if result.get("source_sha256",digest)!=digest or doc.get("source_sha256",digest)!=digest:
        raise ValueError("The voice layer and chapter must refer to the same UTF-8 source")
    if previous and (previous["format"],previous["book"],previous["chapter"])!=(FORMAT,book,chapter-1):
        raise ValueError("Voice history must come from the preceding chapter of the same book")
    people=deepcopy(previous["people"]) if previous else {}
    quotes=result.get("quotes",result.get("rows",[]))
    cast=result["cast"]
    ids={p["id"] for p in cast}
    for who in ids:people.setdefault(who,start_state())
    hints={p["id"]:name_model().predict(p["name"]) for p in cast} if use_names else {}
    passage=Passage(text,cast,quotes)
    events=pronoun_evidence(text,cast,quotes,passage=passage,use_literary=chapter_review)+description_evidence(text,cast,quotes)
    unique={}
    for event in events:
        a,b=event["start"],event["end"]
        if event["character_id"] not in ids or not (0<=a<b<=event.get("available_at",b)<=len(raw)):
            raise ValueError("Invalid voice evidence")
        key=(event["character_id"],a,b,event["form"])
        if key not in unique or unique[key]["score"]<event["score"]:unique[key]=event
    order=lambda e:(e.get("available_at",e["end"]),e["end"],e["start"],e["character_id"])
    probable=[e for e in unique.values() if e["reason"] in PROBABLE_LINKS]
    events=sorted((e for e in unique.values() if e["reason"] not in PROBABLE_LINKS),key=order)
    index=0
    def consume(stop):
        nonlocal index
        while index<len(events) and events[index].get("available_at",events[index]["end"])<=stop:
            event=events[index]
            observe(people[event["character_id"]],event,chapter)
            index+=1
    output=[None]*len(quotes)
    for i in sorted(range(len(quotes)),key=lambda i:quotes[i]["spans"][-1][1]):
        q=quotes[i];who=q.get("speaker_id")
        consume(q["spans"][-1][1])
        output[i]=dict(q,**choose(people.get(who,start_state()),hints.get(who)))
    consume(len(raw))
    decisions={uid:choose(people[uid],hints.get(uid)) for uid in ids}
    if chapter_review:
        eligible=eligible_people(passage,quotes)
        pending={uid for uid in eligible if uid in ids and decisions[uid]["voice_basis"] in
                 {"unresolved","known-name","nickname","spelling"}}
        direct_cues={(e["start"],e["end"]) for e in events}
        probable=[e for e in probable if (e["start"],e["end"]) not in direct_cues and
                  decisions[e["character_id"]]["gender_hint"] in (None,e["form"]) and
                  decisions[e["character_id"]]["voice_basis"] not in ("conflicting-text","they-default")]
        best={}
        for e in probable:
            owner=e["character_id"];form=e["form"]
            options=best.setdefault(owner,{})
            if form not in options or e["score"]>options[form]["score"]:options[form]=e
        if pending:
            estimates=literary_voices.predict(passage)
            for uid in pending:
                estimate=estimates.get(uid)
                options=best.get(uid,{})
                if estimate:
                    form=estimate["gender"]
                elif len(options)==1 and next(iter(options.values()))["score"]>=.90:
                    form=next(iter(options))
                else:continue
                cue=options.get(form)
                context=dict(voice_default=form,gender_hint=form,voice_provisional=True,
                             voice_basis="probable-pronoun" if cue else "chapter-context",
                             voice_confidence=cue["score"] if cue else estimate["score"],voice_evidence=None)
                if cue:
                    context["voice_evidence"]=dict(chapter=chapter,start=cue["start"],end=cue["end"],reason=cue["reason"],form=form)
                if estimate:context["voice_context"]={k:estimate[k] for k in ("cue_count","name_mentions")}
                decisions[uid]=context
        # Preserve evidence the reader had already reached if it supports the chapter decision.
        first={}
        for event in events:
            uid,form=event["character_id"],event["form"]
            if people[uid]["declared"] and event["reason"] not in ("self-pronouns","self-declared-pronouns","declared-pronouns"):
                continue
            first.setdefault((uid,form),dict(chapter=chapter,start=event["start"],end=event["end"],reason=event["reason"],form=form))
        for row in output:
            uid=row.get("speaker_id")
            if uid not in decisions:continue
            final=decisions[uid]
            if row["voice_basis"]==final["voice_basis"] and row["gender_hint"]==final["gender_hint"]:continue
            row.update(final)
            if final["voice_basis"]=="text" and (uid,final["gender_hint"]) in first:
                row["voice_evidence"]=first[uid,final["gender_hint"]]
    enriched=[dict(p,**decisions[p["id"]]) for p in cast]
    return dict(result,cast=enriched,quotes=output,voice_events=sorted(events+probable,key=order),voice_revision="chapter-voices/v2",
                voice_state=dict(format=FORMAT,book=book,chapter=chapter,source_sha256=digest,people=people))
