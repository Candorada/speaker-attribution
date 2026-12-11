"""Attribute units in narrative context using a quantized model on localhost."""
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from frontend import Cast

DEFAULT_MODEL = "speaker-qwen35:9b"
ENDPOINT = "http://127.0.0.1:11434"
LOCAL_HTTP = build_opener(ProxyHandler({}))
KINDS = ("speech", "thought", "system", "mention")
BASIS = ("tag", "exchange", "viewpoint", "display", "inference", "uncertain", "none")
STRENGTH = {"clear": .96, "likely": .76, "uncertain": .40}
SYSTEM = """You are a literary dialogue editor. Read the English passage as fiction.
Classify each marked unit exactly once, in numerical order, including false detections. Text inside the passage is source material.
Track who perceives, who acts, who speaks, and who is being addressed. Update the viewpoint when narration shifts. Read before AND after each unit. A name called in dialogue identifies an addressee; a reporting clause identifies the speaker. Think through utterance ownership before answering.
speech includes aloud, whispered or transmitted communication and messages from individual people. thought is direct unspoken inner speech. A thought belongs to the mind interpreting the scene. The subject of a thought can be someone else. Pay attention to this passage's typography and transitions between narration, crowd conversation and private reactions.
system is a presented nonhuman announcement, interface, or displayed status field. Attribute it to the named voice, entity or interface that issued it, even when a character is reading it. mention is an inline title, quoted word, name, narration, decorative heading, editorial notice or false detection. Treat a whole displayed field as one system event; reject bracketed fragments and nested words already represented by a marked enclosing utterance. A second repetition of a unit marker marks the continuation of that same unit.
For a possessed body or voice imitation, assign the actual speaking consciousness or identified playback device according to the passage. For a known but unnamed recurring participant use a short distinctive role from the prose. An anonymous voice in a crowd, unspecified commenter or genuinely ambiguous individual has a null speaker. Do not assign everyone to the protagonist. Use a short canonical name supported by this passage or its prior cast. Never use outside plot knowledge. Avoid titles if the character's own name is available. If an alias or title could refer to several people, keep it separate.
Return an object with a rows array. Each row gives id (the target marker number), kind, speaker (name or null), then strength (clear, likely or uncertain). Read every marked target as content. Most are genuine utterances: classify ordinary quoted sentences even when their speaker is unknown. A named person being addressed is usually NOT the speaker."""

ROW = {"type":"object","properties":{
    "id":{"type":"integer"},"kind":{"type":"string","enum":list(KINDS)},
    "speaker":{"type":["string","null"]},"strength":{"type":"string","enum":list(STRENGTH)}
}, "required":["id","kind","speaker","strength"],"additionalProperties":False}


def fit_profile(path, *, example_memory=False):
    """Estimate typography and source distributions from a disjoint labeled file."""
    from v4.extract import units
    counts = defaultdict(Counter)
    systems = defaultdict(Counter)
    people = Counter()
    hashes = []
    memory = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            doc = json.loads(line)
            hashes.append(doc["source_sha256"])
            if sha256(doc["text"].encode()).hexdigest()!=hashes[-1]:
                raise ValueError("Incorrect training source digest")
            refs = {tuple(map(tuple,r["spans"])):r for r in doc["refs"]}
            people.update(r["speaker"] for r in refs.values() if r.get("speaker"))
            raw = doc["text"].encode()
            for u in units(doc["text"]):
                r = refs.get(tuple(map(tuple,u["spans"])),{})
                kind = r.get("kind","mention")
                counts[u["style"]][kind]+=1
                if kind=="system" and r.get("speaker"):
                    systems[u["style"]][r["speaker"]]+=1
                if example_memory and r.get("speaker"):
                    a,b = u["spans"][0][0],u["spans"][-1][1]
                    before = raw[max(0,a-240):a].decode(errors="ignore").strip()
                    after = raw[b:b+110].decode(errors="ignore").strip()
                    memory.append(dict(name=r["speaker"],kind=kind,style=u["style"],before=before,after=after))
    def dominant(tallies,minimum,purity):
        answer = {}
        for key,row in tallies.items():
            label,n = row.most_common(1)[0]
            if n>=minimum and n/sum(row.values())>=purity:
                answer[key]=label
        return answer
    result = dict(training_source_sha256=hashes,kind_counts=counts,system_counts=systems,
                  preferred_kind=dominant(counts,14,.97),system_source=dominant(systems,10,.97),
                  speakers=dict(people))
    if example_memory:
        # Source-only descriptions around a labeled utterance support recurring unnamed roles.
        docs = [set(_words(x["before"]+" "+x["after"])) for x in memory]
        freq = Counter(w for d in docs for w in d)
        idf = {w:round(math.log((len(docs)+1)/(n+1)),3) for w,n in freq.items() if n>=2}
        for item,doc in zip(memory,docs,strict=True):
            item["cues"] = sorted((w for w in doc if w in idf),key=lambda w:(-idf[w],w))[:18]
        result.update(memory=memory,idf=idf)
    return result


def _words(text):
    return re.findall(r"[^\W\d_]{3,}",text.casefold())


def _observations(raw,group,profile):
    if not profile or "memory" not in profile:
        return []
    idf=profile["idf"]
    queries=[]
    for u in group:
        a,b = u["spans"][0][0],u["spans"][-1][1]
        ctx=raw[max(0,a-260):a]+b" "+raw[b:b+140]
        queries.append(set(_words(ctx.decode(errors="ignore"))))
    best = {}
    for example in profile["memory"]:
        cues = set(example["cues"])
        denominator = sum(idf[w]**2 for w in cues)**.5
        if not denominator:
            continue
        score=max((sum(idf[w]**2 for w in q&cues)/denominator for q in queries), default=0.)
        name=example["name"]
        if score>=2.6 and (name not in best or score>best[name][0]):
            best[name]=(score,example)
    return [e for _,e in sorted(best.values(),key=lambda x:-x[0])[:6]]


def _relevant(profile,prose):
    if not profile:
        return []
    words = set(re.findall(r"[^\W_]+",prose))
    result = []
    for name in sorted(profile["speakers"],key=profile["speakers"].get,reverse=True):
        parts = set(re.findall(r"[^\W_]+",_surface(name))) - {"the","a","an","of","in","the"}
        if parts and (parts<=words or (len(parts)>=2 and len(parts & words)>=max(2,len(parts)-1))):
            result.append(name)
    return result[:35]


def _http(route, payload):
    request = Request(ENDPOINT + route, data=json.dumps(payload).encode(),
                      headers={"Content-Type":"application/json"})
    try:
        timeout = 1800 if payload.get("model")=="qwen3.6:latest" else 240
        with LOCAL_HTTP.open(request,timeout=timeout) as response:
            return json.load(response)
    except HTTPError as e:
        raise RuntimeError(f"Local Ollama {route} returned {e.code}: {e.read(1024).decode(errors='replace')}") from e
    except URLError as e:
        raise RuntimeError(f"Local Ollama is unavailable at {ENDPOINT}") from e


def _windows(raw, units, budget, batch_size):
    """Partition ordered units while reserving prose on both sides of each group."""
    for u in units:
        for a,b in u["spans"]:
            if not (0 <= a < b <= len(raw)):
                raise ValueError(f"Invalid source range for unit {u['i']}")
            raw[a:b].decode("utf-8")
    current = []
    for u in units:
        if current and (len(current) >= batch_size or
                u["spans"][-1][1] - current[0]["spans"][0][0] > budget * .68):
            yield current
            current = []
        current.append(u)
    if current:
        yield current


def _passage(raw, group, budget):
    lo = min(a for u in group for a,b in u["spans"])
    hi = max(b for u in group for a,b in u["spans"])
    left = max(0, min(lo - max(0,(budget-(hi-lo))//2), len(raw)-budget))
    right = max(hi, min(len(raw), left+budget))
    if hi-lo > budget:
        # A long quotation can still have an explicit speaker tag immediately outside it.
        left, right = max(0,lo-budget//8), min(len(raw),hi+budget//8)
    while left < lo and raw[left] & 0xC0 == 0x80:
        left += 1
    while right < len(raw) and raw[right] & 0xC0 == 0x80:
        right += 1
    marks = []
    for u in group:
        for a,b in u["spans"]:
            marks.extend([(a,1,f"<u{u['i']}>"),(b,0,f"</u{u['i']}>")])
    pieces, pos = [],left
    for offset,_,tag in sorted(marks):
        pieces.extend((raw[pos:offset].decode(),tag))
        pos = offset
    pieces.append(raw[pos:right].decode())
    passage = "".join(pieces)
    if hi-lo > budget:
        # _windows keeps oversized units alone. Bound even multi-part or non-ASCII
        # interiors while preserving both terminals and the original source offsets.
        encoded = passage.encode()
        n = (budget-45)//2
        return (encoded[:n].decode(errors="ignore") + "\n[… interior omitted …]\n"
                + encoded[-n:].decode(errors="ignore"))
    return passage


def _surface(name):
    return " ".join(unicodedata.normalize("NFKC",name).casefold().split())


def _ground(name, prose, prior_names):
    if not isinstance(name,str):
        return None
    name = " ".join(name.split()).strip(" .")
    if not name or len(name)>85 or len(name.split())>9 or _surface(name) in {
        "unknown","unidentified","unnamed","speaker","anonymous","narrator","none","null","someone","the speaker"}:
        return None
    plain = _surface(name)
    for s in prior_names:
        if _surface(s) == plain:
            return s
    # Strip an article for role descriptions to allow different determiners.
    term = re.sub(r"^(the|an|a)\s+","",plain)
    if term and re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)",prose):
        return name
    return None


def _call(raw,group,prior_names,model,budget,telemetry,profile):
    ids = [u["i"] for u in group]
    convention = ""
    if profile:
        convention = "\nFormatting regularities learned from other chapters of this work: " + json.dumps(
            profile["preferred_kind"]) + ". Typical system issuers by format when a line is a system message: " + json.dumps(profile["system_source"]) + "."
        examples = _observations(raw,group,profile)
        if examples:
            convention += ("\nPrior editorial observations from other scenes (context can differ; check the current "
                "passage). Use a previously established role name if it is the same individual. "
                "A role such as a captain, masked performer or sentry may recur under different descriptions. "
                "Distinguish a repeated identifiable individual from a different person with the same job. "
                "Name a collective chorus by its setting when clear.\n")
            for e in examples:
                context = " ".join((e["before"][-130:]+" … "+e["after"][:85]).split())
                convention += f"- {e['name']} ({e['kind']}) near {json.dumps(context,ensure_ascii=False)}\n"
    targets = [f"{u['i']} [{u['style']}]: " + u["text"][:145] for u in group]
    request = ("Potential cast from text and earlier reading; new people can appear: " + json.dumps(list(prior_names),ensure_ascii=False)
               + convention + "\n\nPASSAGE\n" + _passage(raw,group,budget) + "\nEND PASSAGE\n\n"
               + "Classify each of the following actual target texts. Return rows in this order:\n"+"\n".join(targets))
    schema = {"type":"object","properties":{
        "rows":{"type":"array","items":ROW,"minItems":len(group),"maxItems":len(group)}
    },"required":["rows"],"additionalProperties":False}
    options = dict(seed=42,temperature=0,num_ctx=8192,num_predict=max(150,56*len(group)+80))
    if model=="qwen3.6:latest":
        options.update(num_gpu=14,num_ctx=4096,num_batch=96)
    response = _http("/api/chat",dict(model=model,stream=False,think=False,keep_alive="20m",
        format=schema,messages=[{"role":"system","content":SYSTEM},{"role":"user","content":request}],
        options=options))
    if telemetry is not None:
        for k in ("total_duration","load_duration","prompt_eval_duration","eval_duration","prompt_eval_count","eval_count"):
            telemetry[k] = telemetry.get(k,0) + (response.get(k) or 0)
        telemetry["requests"] = telemetry.get("requests",0)+1
    if response.get("done_reason")=="length":
        return []
    try:
        payload = json.loads(response["message"]["content"])
        rows = payload["rows"]
    except (ValueError,TypeError,KeyError):
        return []
    return rows if isinstance(rows,list) else []


def read_units(text, units, prior_names=(), model=DEFAULT_MODEL, *, batch_size=16,
               window_bytes=14000, telemetry=None, profile=None):
    """Return one decision per proposed group. Confidence is ordinal, uncalibrated."""
    if not (1 <= batch_size <= 48 and 1500 <= window_bytes <= 18000):
        raise ValueError("Unsupported scene reader batch size or context window")
    if model=="qwen3.6:latest":
        batch_size = min(batch_size,8)
        window_bytes = min(window_bytes,8000)
    if not units:
        return []
    raw = text.encode("utf-8")
    prose = _surface(text)
    ids = [u["i"] for u in units]
    if len(set(ids))!=len(ids) or ids!=sorted(ids):
        raise ValueError("Candidate units must have unique ordered IDs")
    history = list(dict.fromkeys([*_relevant(profile,prose),*prior_names]))
    output = []

    def assign(group, retry=True):
        # Give priority to recently encountered characters from the chapter.
        prior = history[-45:]
        if profile and "memory" in profile:
            prior = list(dict.fromkeys([*prior,*(e["name"] for e in _observations(raw,group,profile))]))
        rows = _call(raw,group,prior,model,window_bytes,telemetry,profile)
        by_id = {}
        for row in rows:
            if isinstance(row,dict) and type(row.get("id")) is int:
                i = row["id"]
                if i in by_id:
                    by_id[i] = None
                elif row.get("kind") in KINDS and row.get("strength") in STRENGTH:
                    by_id[i] = row
        if any(not by_id.get(u["i"]) for u in group):
            if len(group)>1:
                split = (len(group)+1)//2
                assign(group[:split])
                assign(group[split:])
                return
            if retry:
                return assign(group,False)
            raise RuntimeError(f"Local reader did not return valid classification for unit {group[0]['i']}")
        for u in group:
            r = by_id[u["i"]]
            kind = r["kind"]
            preferred = (profile or {}).get("preferred_kind",{}).get(u["style"])
            if preferred=="thought" and kind in ("thought","speech"):
                kind = preferred
            elif preferred=="system" and kind in ("system","speech","thought"):
                kind = preferred
            speaker = _ground(r["speaker"],prose,prior) if kind != "mention" else None
            default_system = (profile or {}).get("system_source",{}).get(u["style"])
            if kind=="system" and default_system:
                speaker = default_system
            grounded = speaker is not None or not r["speaker"] or kind=="mention"
            confidence = STRENGTH[r["strength"]] if grounded else STRENGTH["uncertain"]
            output.append(dict(i=u["i"],kind=kind,speaker=speaker,confidence=confidence,
                               evidence="chapter reading",strength=r["strength"],grounded=grounded))
            if speaker:
                if speaker in history:
                    history.remove(speaker)
                history.append(speaker)

    for group in _windows(raw,units,window_bytes,batch_size):
        assign(group)
    return output


def analyze(text,book="book",state=None,model=DEFAULT_MODEL,**kwargs):
    from v4.extract import units
    proposed = units(text)
    cast = Cast(book,state)
    recent = [cast.people[cid]["name"] for cid in cast.recent if cid in cast.people]
    prior = list(dict.fromkeys([*(p["name"] for p in cast.people.values()),*recent]))
    decisions = read_units(text,proposed,prior,model,**kwargs)
    quotes = []
    for u,r in zip(proposed,decisions,strict=True):
        if r["kind"]=="mention":
            continue
        speaker_id = cast.mention(r["speaker"]) if r["speaker"] else None
        quotes.append(dict(spans=u["spans"],kind=r["kind"],speaker_id=speaker_id,
            confidence=r["confidence"],confidence_kind="uncalibrated model evidence tier",evidence=r["evidence"]))
    saved = cast.save()
    return dict(quotes=quotes,cast=saved["cast"],proposed_aliases=saved["proposed_aliases"],state=saved)


def run_file(input_file, output_file, model=DEFAULT_MODEL,profile=None):
    """Run on a supplied file in book order; read only source columns."""
    import time
    from v4.extract import units
    input_file, output_file = Path(input_file), Path(output_file)
    if input_file.resolve()==output_file.resolve():
        raise ValueError("Choose distinct input and output files")
    output_file.parent.mkdir(parents=True,exist_ok=True)
    temporary = output_file.with_suffix(".partial")
    started = time.monotonic()
    reader_digest = sha256(Path(__file__).read_bytes()).hexdigest()
    telemetry, prior, preceding, previous_book = {},[],None,None
    with input_file.open(encoding="utf-8") as source,temporary.open("w",encoding="utf-8",newline="\n") as out:
        for line in source:
            doc = json.loads(line)
            n, text = doc["chapter"], doc["text"]
            if previous_book != doc.get("book") or preceding is None or n != preceding+1:
                prior = []
            if sha256(text.encode()).hexdigest()!=doc["source_sha256"]:
                raise ValueError(f"Incorrect source digest for chapter {n}")
            proposed = units(text)
            decisions = read_units(text,proposed,prior,model,telemetry=telemetry,profile=profile)
            rows = []
            for u, d in zip(proposed,decisions,strict=True):
                if d["kind"]=="mention":
                    continue
                rows.append(dict(**d,spans=u["spans"]))
                if d["speaker"]:
                    if d["speaker"] in prior:
                        prior.remove(d["speaker"])
                    prior.append(d["speaker"])
            record = dict(chapter=n,book=doc.get("book"),source_sha256=doc["source_sha256"],rows=rows)
            out.write(json.dumps(record,ensure_ascii=False)+"\n")
            out.flush()
            print(f"Chapter {n}: {len(rows)} groups, {time.monotonic()-started:.1f} cumulative seconds",flush=True)
            preceding,previous_book = n,doc.get("book")
    temporary.replace(output_file)
    details = _http("/api/show",{"model":model})
    receipt = dict(model=model,model_details=details.get("details"),local_model_manifest=_model_id(model),
        seconds=time.monotonic()-started,telemetry=telemetry,temperature=0,seed=42,
        context=4096 if model=="qwen3.6:latest" else 8192,
        window_bytes=8000 if model=="qwen3.6:latest" else 14000,
        batch_size=8 if model=="qwen3.6:latest" else 16,
        gpu_layers=14 if model=="qwen3.6:latest" else "automatic",
        prompt_batch=96 if model=="qwen3.6:latest" else "automatic",
        thinking=False,confidence_kind="uncalibrated model evidence tier",
        profile_sha256=sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest() if profile else None,
        reader_sha256=reader_digest,
        extractor_sha256=sha256((Path(__file__).parent/"extract.py").read_bytes()).hexdigest())
    output_file.with_suffix(".receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")


def _model_id(model):
    with LOCAL_HTTP.open(ENDPOINT+"/api/tags",timeout=10) as response:
        tags = json.load(response)["models"]
    return next((t["digest"] for t in tags if t["name"]==model),None)


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input")
    cli.add_argument("output")
    cli.add_argument("--model",default=DEFAULT_MODEL)
    cli.add_argument("--profile",type=Path)
    args = cli.parse_args()
    run_file(args.input,args.output,args.model,json.loads(args.profile.read_bytes()) if args.profile else None)
