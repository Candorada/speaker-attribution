"""Fetch the pinned Qwen base in validated HTTP ranges and check official LFS digests."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time

import requests

REPO="Qwen/Qwen3-4B-Instruct-2507"
REV="cdbee75f17c01a7cc42f958dc650907174af0554"
DEST=Path(os.environ.get("ATTRIBUTION_QWEN_BASE",str(Path(__file__).resolve().parents[1] / "artifacts/pretrained/Qwen3-4B-Instruct-2507")))
BLOCK=16*1024*1024


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def fetch_piece(url, dest, start, end, size):
    for attempt in range(5):
        try:
            with requests.get(url+f"?download=true&piece={start}",headers={"Range":f"bytes={start}-{end}"},
                              timeout=(15,75),stream=True) as resp:
                resp.raise_for_status()
                if resp.headers.get("Content-Range")!=f"bytes {start}-{end}/{size}":
                    raise IOError("Unexpected range response")
                with dest.open("r+b") as output:
                    output.seek(start);count=0
                    for block in resp.iter_content(512*1024):
                        output.write(block);count+=len(block)
                if count!=end-start+1:
                    raise IOError("Partial transfer")
            return
        except (requests.RequestException,IOError):
            if attempt==4:raise
            time.sleep(2**attempt)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    resp=requests.get(f"https://huggingface.co/api/models/{REPO}/tree/{REV}",params={"expand":"true"},timeout=30)
    resp.raise_for_status()
    files=[f for f in resp.json() if f["type"]=="file" and
           (f["path"].endswith((".safetensors",".json",".txt",".jinja")) or f["path"]=="LICENSE")]
    for f in files:
        name=f["path"];path=DEST/name;url=f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"
        lfs=f.get("lfs",{})
        if not name.endswith(".safetensors"):
            if not path.exists():
                r=requests.get(url,timeout=60);r.raise_for_status();path.write_bytes(r.content)
            continue
        if path.is_file() and path.stat().st_size==f["size"] and digest(path)==lfs["oid"]:
            continue
        tmp=path.with_suffix(".ranged-part")
        with tmp.open("wb") as stream:stream.truncate(f["size"])
        ranges=range(0,f["size"],BLOCK)
        with ThreadPoolExecutor(max_workers=10) as pool:
            futures=[pool.submit(fetch_piece,url,tmp,start,min(start+BLOCK,f["size"])-1,f["size"]) for start in ranges]
            for i,future in enumerate(as_completed(futures),1):
                future.result()
                if i%48==0:print(name,i,"/",len(ranges),flush=True)
        if digest(tmp)!=lfs["oid"]:raise ValueError(f"{name} checksum mismatch")
        tmp.replace(path)
    (DEST/"speaker-study-revision.json").write_text(json.dumps(dict(repo=REPO,revision=REV,
        weights={f["path"]:f["lfs"]["oid"] for f in files if f["path"].endswith(".safetensors")}),indent=2))


if __name__=="__main__":
    main()
