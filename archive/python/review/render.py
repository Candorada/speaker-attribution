"""Embed a speaker review package in the offline reader."""
import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SLOT = '<script id="embedded" type="application/json"></script>'


def render(package, output):
    package, output = Path(package), Path(output)
    if output.resolve() in (package.resolve(), (HERE / "reader.html").resolve()):
        raise ValueError("Choose a separate output HTML file.")
    data = json.loads(package.read_bytes())
    if (data.get("format"), data.get("version")) != ("speaker-review", 1):
        raise ValueError("Expected speaker-review version 1.")
    source = data["source"]
    if hashlib.sha256(source["text"].encode("utf-8")).hexdigest() != source["sha256"]:
        raise ValueError("Source text differs from its stored SHA-256.")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (HERE / "reader.html").read_text(encoding="utf-8")
    if template.count(SLOT) != 1:
        raise RuntimeError("The reader's embedded data slot has changed.")
    html = template.replace(SLOT, SLOT.replace("></script>", ">" + payload + "</script>"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(html.encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.package, args.output)
