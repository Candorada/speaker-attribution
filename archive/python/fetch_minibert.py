"""Reproduce the exact upstream model snapshot with verified downloads."""
import hashlib
import os
from pathlib import Path
from urllib.request import urlretrieve


REVISION = "5e123abc2480f0c4b4cac186d3b3f09299c258fc"
MODEL = "prajjwal1/bert-mini"
FILES = {
    "config.json": "d32ac9faf7e47097bea0395fd2e0cc8afc9ce038ad7fa41bdffa37386972b524",
    "pytorch_model.bin": "f7902e759e678cf77852a40a710e79bb83acb475c44c177773246d610818a5db",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for filename, expected in FILES.items():
        target = destination / filename
        if target.is_file() and digest(target) == expected:
            continue
        temporary = target.with_suffix(target.suffix + ".part")
        urlretrieve(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{filename}", temporary)
        if digest(temporary) != expected:
            raise ValueError(f"{filename} failed SHA-256 verification")
        os.replace(temporary, target)


if __name__ == "__main__":
    fetch(Path(__file__).parent / "artifacts/pretrained")
