"""Attribute a UTF-8 chapter and save its JSON, interactive offline reader, and optional book state."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import tempfile

from v4.eval_metrics import KINDS, validate_rows
from v4.packages import emit, make_raw, write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "artifacts/v4/deployment.json"


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_deployment(path):
    cfg = json.loads(path.read_bytes())
    if cfg.get("format") != "speaker-deployment/v1" or not cfg.get("model_id"):
        raise ValueError(f"Invalid deployment descriptor: {path}")
    if cfg.get("consensus_student") and cfg.get("viewpoint_student"):
        raise ValueError("Choose either consensus or viewpoint fusion for one deployment")
    if cfg.get("role_memory") and cfg.get("continuity_memory"):
        raise ValueError("The continuity model already includes the role-resolution stage")
    for name, expected in cfg.get("files", {}).items():
        file = path.parent / name
        if digest(file) != expected:
            raise ValueError(f"Inference file differs from deployment: {file}")
    return cfg


def reader(text, prior, cfg, directory):
    from v4.extract import units
    from v4 import local_reader as impl
    if cfg.get("reader_code"):
        filename = cfg["reader_code"]
        if filename not in cfg.get("files", {}):
            raise ValueError("The chosen reader snapshot needs a deployment hash")
        spec = importlib.util.spec_from_file_location("speaker_frozen_reader", directory / filename)
        impl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(impl)
    tag = cfg["model"]
    if cfg.get("local_model_manifest") and impl._model_id(tag) != cfg["local_model_manifest"]:
        raise ValueError(f"The local Ollama tag {tag} differs from the frozen model")
    profile = json.loads((directory / cfg["profile"]).read_bytes()) if cfg.get("profile") else None
    recent = list((prior or {}).get("recent_names", []))
    proposals = units(text)
    options = dict(cfg.get("reader_options", {}))
    if profile is not None:
        options["profile"] = profile
    decisions = impl.read_units(text, proposals, recent, tag, **options)
    rows = []
    for u, decision in zip(proposals, decisions, strict=True):
        if decision["kind"] not in KINDS:
            continue
        rows.append(dict(decision, spans=u["spans"]))
        name = decision["speaker"]
        if name:
            if name in recent:
                recent.remove(name)
            recent.append(name)
    return rows, {"recent_names": recent}


def predict(text, book, number, prior, cfg, directory, device):
    if cfg["engine"] == "local-reader":
        prior = prior or {}
        rows, reader_state = reader(text, prior.get("reader"), cfg, directory)
        state = {"reader":reader_state}
        compact = cfg.get("viewpoint_student") or cfg.get("consensus_student")
        if compact:
            from v4.student import predict_chapter
            student_rows, state["student"] = predict_chapter(text,book,state=prior.get("student"),
                model_dir=directory / compact,device=device,return_state=True)
            if cfg.get("consensus_student"):
                from v4.consensus import selective
                rows = selective(rows,student_rows,cfg["consensus_cutoffs"])
            else:
                from v4.fusion import combine
                rows = combine(rows,student_rows)
        return rows,state
    if cfg["engine"] == "student":
        from v4.student import predict_chapter
        return predict_chapter(text, book, state=prior, model_dir=directory / cfg["model_dir"],
                               device=device, return_state=True)
    if cfg["engine"] == "lora":
        from peft import PeftModel
        from v4.extract import units
        from v4.lora_reader import batches, model_and_tokenizer, passage, predict_group
        model, tokenizer = model_and_tokenizer()
        if cfg.get("adapter"):
            model = PeftModel.from_pretrained(model, directory / cfg["adapter"])
        model.eval()
        raw = text.encode("utf-8")
        rows = []
        for group in batches(units(text)):
            part = predict_group(model, tokenizer, passage(raw, group), group)
            if part is None:
                part = [r for u in group for r in predict_group(model, tokenizer, passage(raw, [u]), [u])]
            rows.extend(part)
        return rows, None
    raise ValueError(f"Unsupported chapter engine: {cfg['engine']}")


def infer_chapter(text,book,number,previous,cfg,directory,device=None):
    # Grid evaluation resets contextual predictions across gaps; stable book IDs persist.
    prior = previous.get("engine_state") if previous.get("book")==book and number==previous.get("chapter",0)+1 else None
    rows, engine_state = predict(text, book, number, prior, cfg, directory, device or cfg.get("device","cpu"))
    if cfg.get("continuity_memory"):
        from v4.role_continuity import predict as resolve_continuity
        memory = json.loads((directory / cfg["continuity_memory"]).read_bytes())
        rows,continuity = resolve_continuity(text,rows,number,book,memory,(prior or {}).get("continuity",[]))
        if engine_state is None:
            engine_state = {}
        engine_state["continuity"] = continuity
    elif cfg.get("role_memory"):
        from v4.roles import resolve
        memory = json.loads((directory / cfg["role_memory"]).read_bytes())
        rows = resolve(text,rows,number,book,memory)
    if cfg.get("verifier_memory"):
        from v4.identity import verify
        from v4.local_reader import _model_id
        model = cfg.get("verifier_model", cfg["model"])
        if cfg.get("verifier_model_manifest") and _model_id(model) != cfg["verifier_model_manifest"]:
            raise ValueError(f"The local verifier tag {model} differs from the frozen model")
        memory = json.loads((directory / cfg["verifier_memory"]).read_bytes())
        history = (prior or {}).get("verifier_history", [])
        verified = verify(text,rows,number,book,memory,history,model)
        if cfg.get("verifier_speech_only"):
            verified = [v if r["kind"]=="speech" else r for v,r in zip(verified,rows,strict=True)]
        if engine_state is None:
            engine_state = {}
        engine_state["verifier_history"] = list(dict.fromkeys([*history,*(r["speaker"] for r in verified if r["speaker"])]))[-32:]
        rows = verified
    if cfg.get("explicit_tags"):
        from v4.explicit import apply
        rows = apply(text,rows)
    if "assignment_threshold" in cfg:
        from v4.operating_point import apply
        rows = apply(rows,cfg["assignment_threshold"])
    validate_rows(rows,text.encode("utf-8"),False)
    return [r for r in rows if r["kind"] in KINDS],engine_state


def output_paths(output):
    if output.suffix.lower() != ".json":
        raise ValueError("Use a .json filename for --output")
    stem = output.name.removesuffix(".speaker-review.json") if output.name.endswith(".speaker-review.json") else output.stem
    return tuple(output.with_name(stem + ext) for ext in (".json", ".speaker-review.json", ".html"))


def chapter(input_path, output, book, number=None, state_in=None, state_out=None,
            deployment=DEFAULT, device=None, title=None):
    deployment = Path(deployment).resolve()
    compact_file, review_file, html_file = output_paths(Path(output).resolve())
    paths = [Path(input_path).resolve(), deployment, compact_file, review_file, html_file]
    if state_out is not None:
        state_out = Path(state_out).resolve()
        paths.append(state_out)
    if state_in is not None:
        state_in = Path(state_in).resolve()
        if state_in != state_out:
            paths.append(state_in)
    if len(set(paths)) != len(paths):
        raise ValueError("The chapter, deployment, output files, and book state require separate paths")
    if not book.strip():
        raise ValueError("Supply the stable book ID used for this title")
    cfg = load_deployment(deployment)
    deployment_hash = digest(deployment)
    previous = json.loads(state_in.read_bytes()) if state_in else {}
    if state_in and (previous.get("format"),previous.get("book"),previous.get("deployment_sha256")) != (
            "speaker-book-state/v1", book, deployment_hash):
        raise ValueError("Book ID, deployment, or state version differs from the supplied book state")
    last = previous.get("chapter", 0)
    number = number if number is not None else last + 1
    if number <= last:
        raise ValueError("Chapter number must follow the supplied book state")
    raw = Path(input_path).read_bytes()
    text = raw.decode("utf-8")
    source = dict(book=book, chapter=number, text=text, title=title, source_sha256=sha256(raw).hexdigest())
    rows,engine_state = infer_chapter(text,book,number,previous,cfg,deployment.parent,device)
    model_id = cfg["model_id"]
    info = {"label":cfg.get("label",model_id), "confidence_basis":cfg["confidence_basis"]}
    review, roster = make_raw(source, {model_id:{"rows":rows}}, {model_id:info}, model_id, "inference",
                             previous.get("roster"))
    review["deployment_sha256"] = deployment_hash
    utterances = []
    for quote in review["quotes"]:
        entry = quote["predictions"][model_id]
        pid = entry["speaker_id"]
        utterances.append(dict(id=quote["id"], spans=quote["spans"], kind=entry["kind"],
            speaker_id=pid, speaker_label=entry["speaker"], status="assigned" if pid else "unknown",
            confidence=entry["confidence"], confidence_basis=entry["confidence_basis"], unknown_probability=entry["unknown_probability"],
            candidates=entry["candidates"],evidence=entry["evidence"],tag_spans=entry["tag_spans"]))
    result = dict(format="speaker-attribution/v1", book=book, chapter=number,
        title=title or f"Chapter {number}", source_sha256=source["source_sha256"],
        source_bytes=len(raw), span_unit="utf8-bytes-half-open", model=model_id,
        deployment_sha256=deployment_hash, confidence_basis=info["confidence_basis"],
        cast=review["cast"], proposed_aliases=review["proposed_aliases"], quotes=utterances)
    state = dict(format="speaker-book-state/v1", book=book, chapter=number,
                 deployment_sha256=deployment_hash, source_sha256=source["source_sha256"],
                 engine_state=engine_state, roster=roster.selected_state)
    compact_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=compact_file.parent) as tmp:
        stage = Path(tmp) / "chapter"
        emit(review, stage)
        write_json(Path(tmp) / "compact.json", result)
        stage.with_suffix(".speaker-review.json").replace(review_file)
        stage.with_suffix(".html").replace(html_file)
        (Path(tmp) / "compact.json").replace(compact_file)
    if state_out:
        write_json(state_out, state)
    return compact_file, review_file, html_file


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input",type=Path,help="Raw UTF-8 .txt chapter")
    cli.add_argument("--book",required=True,help="Stable book identifier")
    cli.add_argument("--chapter",type=int,help="Chapter number (defaults to previous plus one, or 1)")
    cli.add_argument("--title",help="Optional display title")
    cli.add_argument("--output",type=Path,required=True,help="Output .json path. HTML and review JSON are written beside it")
    cli.add_argument("--state-in",type=Path)
    cli.add_argument("--state-out",type=Path)
    cli.add_argument("--deployment",type=Path,default=DEFAULT)
    cli.add_argument("--device",choices=("cpu","cuda"),help="Override the deployment's PyTorch device for the compact student")
    a = cli.parse_args()
    for path in chapter(a.input,a.output,a.book,a.chapter,a.state_in,a.state_out,a.deployment,a.device,a.title):
        print(path)


if __name__ == "__main__":
    main()
