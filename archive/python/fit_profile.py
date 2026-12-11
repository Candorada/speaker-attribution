"""Fit the historical continuity pipeline to a local book's labeled training chapters."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from v4.prompts.profiled import fit_profile
from v4.role_continuity import fit as fit_continuity
from v4.roles import fit as fit_roles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, help="Local UTF-8 JSON Lines training set")
    parser.add_argument("output", type=Path, help="New directory for this book's model")
    parser.add_argument("--model", default="speaker-qwen35:9b", help="Installed Ollama tag")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    directory = args.output.resolve()
    reader = root / "v4/prompts/profiled.py"
    student = root / "artifacts/v4/student/model"
    if not (student / "model.safetensors").is_file():
        parser.error("Extract the desktop weights under archive/python before fitting.")
    profile = fit_profile(args.train)
    if not profile["training_source_sha256"]:
        parser.error("Training data is empty.")
    directory.mkdir(parents=True, exist_ok=False)
    profile_path = directory / "profile.json"
    roles = directory / "roles.json"
    memory = directory / "continuity.json"
    profile_path.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")
    fit_roles(args.train, roles)
    fit_continuity(args.train, roles, memory)

    def relative(path):
        return Path(os.path.relpath(path, directory)).as_posix()

    cfg = dict(format="speaker-deployment/v1", model_id="local-book-continuity",
               label="Reader with locally fitted role continuity", engine="local-reader",
               model=args.model, reader_code=relative(reader), profile=profile_path.name,
               continuity_memory=memory.name, viewpoint_student=relative(student),
               explicit_tags=True, device="cpu", assignment_threshold=0.0,
               confidence_basis="Uncalibrated model score or explicit textual evidence.",
               files={relative(p): sha256(p.read_bytes()).hexdigest()
                      for p in (reader, profile_path, memory)})
    output = directory / "deployment.json"
    output.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
