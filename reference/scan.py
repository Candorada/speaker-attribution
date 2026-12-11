"""Scan English UTF-8 prose with Phone v3 and chapter voices on a desktop."""
import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import address
from .context import Pieces, groups
from .neural import SpeakerReader
from .ranking import apply_logits, logits_for_groups
from .voice.profile import apply_voice


ROOT = Path(__file__).resolve().parents[1]
SPEAKER = ROOT / "Packages/SpeakerAttribution/Sources/SpeakerAttribution/Resources"
DEFAULT_WEIGHTS = ROOT / "weights/phone-v3"


def built_library():
    build = ROOT / "reference/build"
    for folder in (build / "Release", build):
        for name in ("speaker_core.dll", "libspeaker_core.so", "libspeaker_core.dylib"):
            path = folder / name
            if path.is_file():
                return path
    raise FileNotFoundError("Build reference/CMakeLists.txt first or supply --library.")


class Detector:
    """Create one instance per worker and reuse it across chapters."""

    def __init__(self, weights=DEFAULT_WEIGHTS, library=None, device="cpu"):
        self.device = device
        if device == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.native = ctypes.CDLL(str(Path(library or built_library()).resolve()))
        pointer = ctypes.c_char_p
        self.native.sa_infer_json.argtypes = [
            pointer, ctypes.c_size_t, pointer, ctypes.c_int, pointer, pointer, ctypes.c_size_t
        ]
        self.native.sa_infer_json.restype = ctypes.c_void_p
        self.native.sa_free.argtypes = [ctypes.c_void_p]
        self.native.sa_free.restype = None
        self.proposal_weights = (SPEAKER / "speaker.bin").read_bytes()
        self.policy = json.loads((SPEAKER / "policy.json").read_bytes())
        self.pieces = Pieces(SPEAKER / "vocab.txt")
        folder = Path(weights)
        config = json.loads((folder / "config.json").read_bytes())
        self.model = SpeakerReader(config["encoder"])
        self.model.load_state_dict(load_file(str(folder / "model.safetensors")))
        self.model.eval().to(device)

    def scan_speakers(self, source: bytes, book: str, chapter: int, previous=None):
        if len(source) > 262_144:
            raise ValueError("The maximum chapter size is 262,144 UTF-8 bytes.")
        if not book or "\x00" in book or len(book.encode()) > 256:
            raise ValueError("The book ID must occupy 1 to 256 UTF-8 bytes with no NULs.")
        if not 1 <= chapter <= 2147483647:
            raise ValueError("The chapter number must be a positive 32-bit integer.")
        text = source.decode("utf-8")
        state = None
        if previous is not None:
            if (previous["book"], previous["chapter"]) != (book, chapter - 1):
                raise ValueError("Pass the complete output of the preceding chapter in this book.")
            state = previous["state"].encode()
            if len(state) > 65_536 or b"\x00" in state:
                raise ValueError("The previous native state exceeds its input limits.")
        ptr = self.native.sa_infer_json(source, len(source), book.encode(), chapter, state,
                                        self.proposal_weights, len(self.proposal_weights))
        if not ptr:
            raise RuntimeError("The native reader could not allocate its result.")
        try:
            raw = json.loads(ctypes.string_at(ptr))
        finally:
            self.native.sa_free(ptr)
        if "error" in raw:
            raise ValueError(raw["error"])
        doc = dict(text=text, book=book, chapter=chapter, source_sha256=sha256(source).hexdigest())
        policy = self.policy
        rows = [r for r in groups(doc, raw, self.pieces, policy["layout"])
                if raw["quotes"][r[0]]["status"] != "assigned"
                or raw["quotes"][r[0]]["confidence"] < policy["keep_above"]]
        updates = logits_for_groups(self.model, rows, self.device)
        result = apply_logits(raw, updates, policy["blend"], policy["cutoff"], policy["keep_above"])
        adjustment = policy["address"]
        return doc, address.apply(doc, result, adjustment["strength"], adjustment["cutoff"])

    def scan(self, source: bytes, book: str, chapter: int, previous=None):
        doc, result = self.scan_speakers(source, book, chapter, previous)
        voice_history = previous["voice_state"] if previous is not None else None
        return apply_voice(doc, result, voice_history, chapter_review=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--book", required=True)
    parser.add_argument("--chapter", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    previous = json.loads(args.previous.read_bytes()) if args.previous else None
    engine = Detector(args.weights, args.library, args.device)
    result = engine.scan(args.source.read_bytes(), args.book, args.chapter, previous)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
