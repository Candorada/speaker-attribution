"""Attribute units in narrative context using a quantized model on localhost."""
import json
import re
import unicodedata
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
Each JSON row gives i (the marker number), k (speech, thought, system or mention), b (the strongest source of evidence), s (a name or null), and v (clear, likely or uncertain). For a mention, s must be null and b none."""

ROW = {"type":"object","properties":{
    "i":{"type":"integer"},"k":{"type":"string","enum":list(KINDS)},
    "b":{"type":"string","enum":list(BASIS)},"s":{"type":["string","null"]},
    "v":{"type":"string","enum":list(STRENGTH)}
}, "required":["i","k","b","s","v"],"additionalProperties":False}


def _http(route, payload):
    request = Request(ENDPOINT + route, data=json.dumps(payload).encode(),
                      headers={"Content-Type":"application/json"})
    try:
        with LOCAL_HTTP.open(request,timeout=240) as response:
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
        prose = raw[pos:offset].decode()
        if len(prose.encode()) > budget:
            n = budget//3
            prose = prose[:n] + "\n[… interior omitted …]\n" + prose[-n:]
        pieces.extend((prose,tag))
        pos = offset
    pieces.append(raw[pos:right].decode())
    return "".join(pieces)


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


def _call(raw,group,prior_names,model,budget,telemetry):
    ids = [u["i"] for u in group]
    request = ("Prior cast, if any: " + json.dumps(list(prior_names),ensure_ascii=False)
               + "\nClassify these marker IDs in this exact order: "+", ".join(map(str,ids))
               + "\n\nPASSAGE\n" + _passage(raw,group,budget) + "\nEND PASSAGE")
    schema = {"type":"object","properties":{
        "rows":{"type":"array","items":ROW,"minItems":len(group),"maxItems":len(group)}
    },"required":["rows"],"additionalProperties":False}
    response = _http("/api/chat",dict(model=model,stream=False,think=False,keep_alive="20m",
        format=schema,messages=[{"role":"system","content":SYSTEM},{"role":"user","content":request}],
        options=dict(seed=42,temperature=0,num_ctx=8192,num_predict=max(150,56*len(group)+80))))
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


def read_units(text, units, prior_names=(), model=DEFAULT_MODEL, *, batch_size=24,
               window_bytes=15500, telemetry=None):
    """Return one decision per proposed group. Confidence is ordinal, uncalibrated."""
    if not (1 <= batch_size <= 48 and 1500 <= window_bytes <= 18000):
        raise ValueError("Unsupported scene reader batch size or context window")
    if not units:
        return []
    raw = text.encode("utf-8")
    prose = _surface(text)
    ids = [u["i"] for u in units]
    if len(set(ids))!=len(ids) or ids!=sorted(ids):
        raise ValueError("Candidate units must have unique ordered IDs")
    history = list(dict.fromkeys(prior_names))
    output = []

    def assign(group, retry=True):
        # Give priority to recently encountered characters from the chapter.
        prior = history[-45:]
        rows = _call(raw,group,prior,model,window_bytes,telemetry)
        by_id = {}
        for row in rows:
            if isinstance(row,dict) and type(row.get("i")) is int:
                i = row["i"]
                if i in by_id:
                    by_id[i] = None
                elif row.get("k") in KINDS and row.get("v") in STRENGTH and row.get("b") in BASIS:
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
            kind = r["k"]
            speaker = _ground(r["s"],prose,prior) if kind != "mention" else None
            grounded = speaker is not None or not r["s"]
            confidence = STRENGTH[r["v"]] if grounded else STRENGTH["uncertain"]
            output.append(dict(i=u["i"],kind=kind,speaker=speaker,confidence=confidence,
                               evidence=r["b"],strength=r["v"],grounded=grounded))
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


def run_file(input_file, output_file, model=DEFAULT_MODEL):
    """Run on a supplied file in book order; read only source columns."""
    from hashlib import sha256
    from pathlib import Path
    import time
    from v4.extract import units
    input_file, output_file = Path(input_file), Path(output_file)
    if input_file.resolve()==output_file.resolve():
        raise ValueError("Choose distinct input and output files")
    output_file.parent.mkdir(parents=True,exist_ok=True)
    temporary = output_file.with_suffix(".partial")
    started = time.monotonic()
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
            decisions = read_units(text,proposed,prior,model,telemetry=telemetry)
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
        seconds=time.monotonic()-started,telemetry=telemetry,temperature=0,seed=42,context=8192,
        window_bytes=15500,thinking=False,confidence_kind="uncalibrated model evidence tier",
        reader_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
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
    args = cli.parse_args()
    run_file(args.input,args.output,args.model)
