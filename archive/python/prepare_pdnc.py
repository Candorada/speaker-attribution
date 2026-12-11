"""Rebuild the book-disjoint PDNC corpus from immutable Git blobs (stdlib only)."""

import ast
import csv
import hashlib
import io
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO = ROOT / "data" / "pdnc"
ORIGIN = "https://github.com/Priya22/project-dialogism-novel-corpus"
REVISION = "e507a27b89a85c1e9710a897ad0b3f5a9ad73dc4"
SALT = "pdnc-book-split-v1/"
TYPES = {"Explicit": "explicit", "Anaphoric": "pronominal", "Implicit": "untagged"}


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def blob(path):
    return git("cat-file", "blob", f"{REVISION}:{path}")


def rows(raw):
    return csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def chapter_starts(raw):
    """Find headings in untouched bytes. Treat any front matter as an initial segment."""
    chapter = rb"(?im)^[ \t]*chapter(?:[ \t]+(?:[0-9]+|[IVXLCDM]+)\b[^\n]*|[ \t]*)$"
    parts = rb"(?im)^[ \t]*(?:book|part)[ \t]+[IVXLCDM]+[ \t]*$"
    roman = rb"(?m)^[ \t]*[IVXLCDM]+\.?[ \t]*$"
    for pattern in (chapter, roman, parts):
        hits = [m.start() for m in re.finditer(pattern, raw)]
        if hits:
            return sorted({0, *hits})
    return [0]


def cast_map(raw):
    cast = {}
    lookup = defaultdict(set)
    for row in rows(raw):
        cid = row["Character ID"]
        if cid in cast:
            raise ValueError(f"Duplicate character ID {cid!r}")
        main = row["Main Name"].strip()
        aliases = {a.strip() for a in ast.literal_eval(row["Aliases"] or "[]")}
        cast[cid] = [main, *sorted(aliases - {"", main})]
        for name in cast[cid]:
            lookup[name.casefold()].add(cid)
    return cast, lookup


def resolve(lookup, name):
    matches = lookup.get(name.strip().casefold(), set())
    return next(iter(matches)) if len(matches) == 1 else None


def prepare_book(book, metadata):
    raw_files = {
        f: blob(f"data/{book}/{f}")
        for f in ("novel_text.txt", "quotation_info.csv", "character_info.csv")
    }
    raw = raw_files["novel_text.txt"]
    text = raw.decode("utf-8")
    starts = chapter_starts(raw)
    cast, lookup = cast_map(raw_files["character_info.csv"])
    quotes = []
    stats = Counter()
    reordered_ids = []
    edge_whitespace_ids = []
    seen_spans = set()
    seen_ids = set()
    for row in rows(raw_files["quotation_info.csv"]):
        qid = row["quoteID"]
        spans = ast.literal_eval(row["quoteByteSpans"])
        segments = ast.literal_eval(row["subQuotationList"])
        label = f"{book}/{qid}"
        if not spans or len(spans) != len(segments) or qid in seen_ids:
            raise ValueError(f"Invalid component count or duplicate ID at {label}")
        seen_ids.add(qid)
        edge_whitespace = False
        for (start, end), expected in zip(spans, segments):
            if not (0 <= start < end <= len(raw)):
                raise ValueError(f"Out-of-bounds UTF-8 byte interval at {label}")
            # Strict decoding also detects offsets in the middle of a UTF-8 sequence.
            actual = raw[start:end].decode("utf-8")
            if actual == expected:
                stats["subspans_exact"] += 1
            elif actual.strip() == expected.strip():
                stats["subspans_edge_whitespace"] += 1
                edge_whitespace = True
            else:
                raise ValueError(f"Source bytes disagree with subQuotationList at {label}")
        if edge_whitespace:
            edge_whitespace_ids.append(qid)
        if spans != sorted(spans):
            reordered_ids.append(qid)
        spans.sort()
        key = tuple(map(tuple, spans))
        if key in seen_spans or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError(f"Duplicate quote or overlapping components at {label}")
        seen_spans.add(key)
        speaker = resolve(lookup, row["speaker"])
        if speaker is None:
            raise ValueError(f"Absent or ambiguous gold speaker at {label}")
        addressees = []
        if row["addressees"] not in ("", "nan"):
            for name in ast.literal_eval(row["addressees"]):
                cid = resolve(lookup, name)
                if cid is not None:
                    addressees.append(cid)
                else:
                    stats["unresolved_addressee_entries"] += 1
        kind = row["quoteType"]
        if kind not in TYPES and kind not in ("", "nan"):
            raise ValueError(f"Unrecognized gold type {kind!r} at {label}")
        kind = TYPES.get(kind, "unspecified")
        quotes.append(dict(id=qid, spans=spans, speaker=speaker, type=kind, addressees=addressees))
        stats[f"type_{kind}"] += 1
        stats["quotes"] += 1
        stats["subspans"] += len(spans)
        stats["multi_span_quotes"] += int(len(spans) > 1)
        stats["reordered_quotes"] += int(qid in reordered_ids)
    quotes.sort(key=lambda q: q["spans"][0][0])
    record = dict(book=book, text=text, chapter_starts=starts, quotes=quotes, characters=cast)
    details = dict(
        title=metadata["Novel Title"], author_code=metadata["Author Code"],
        raw_sha256={f: sha256(value) for f, value in raw_files.items()},
        utf8_byte_length=len(raw), chapter_segments=len(starts), stats=dict(stats),
        reordered_quote_ids=reordered_ids, edge_whitespace_quote_ids=edge_whitespace_ids,
    )
    return record, details


def main():
    if not REPO.exists():
        REPO.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "--quiet", str(REPO)], check=True)
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{REVISION}^{{commit}}"],
                      capture_output=True).returncode:
        git("fetch", "--depth=1", ORIGIN, REVISION)
    metadata = {r["Folder Name"]: r for r in rows(blob("PDNC-Novel-Index.csv"))}
    books = git("ls-tree", "-d", "--name-only", f"{REVISION}:data").decode().splitlines()
    ordered = sorted(books, key=lambda b: sha256((SALT + b).encode()))
    if len(ordered) != 28:
        raise ValueError(f"Expected 28 annotated books at the pin; found {len(ordered)}")
    splits = dict(train=ordered[:20], validation=ordered[20:24], test=ordered[24:])
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        repository=ORIGIN, revision=REVISION, dataset="Project Dialogism Novel Corpus",
        license="CC BY 4.0", citation="Vishnubhotla, Hammond & Hirst (LREC 2022)",
        paper="https://aclanthology.org/2022.lrec-1.628/",
        split_rule=f"Sort folder names by SHA-256(UTF-8('{SALT}' + name)); take 20/4/4.",
        splits=splits, books={}, processed_sha256={},
        spans="Half-open UTF-8 byte intervals into raw Git novel_text.txt, excluding quotation delimiters as annotated. No newline, Unicode or whitespace normalization of source. Each component checked against corresponding subQuotationList item before sorting by start. Edge-whitespace-only source discrepancies retained as annotated.",
        chapter_starts="Inferred text headings in bytes, preferring chapter markers then standalone Roman numerals then part/book markers. Offset 0 included for front matter.",
    )
    totals = Counter()
    for split, names in splits.items():
        stage = out / f"{split}.jsonl.tmp"
        with stage.open("wb") as handle:
            for name in names:
                book, details = prepare_book(name, metadata[name])
                manifest["books"][name] = details
                totals.update(details["stats"])
                handle.write(json.dumps(book, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
        final = out / f"{split}.jsonl"
        stage.replace(final)
        manifest["processed_sha256"][split] = sha256(final.read_bytes())
    manifest["totals"] = dict(totals)
    manifest_path = ROOT / "artifacts" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temp = manifest_path.with_suffix(".json.tmp")
    temp.write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode())
    temp.replace(manifest_path)
    print(json.dumps(manifest["totals"], sort_keys=True))


if __name__ == "__main__":
    main()
