"""Rebuild the source arrays from original, content-addressed public Arrow shards."""
import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import pyarrow as pa
import requests
import torch
from complement.data import OUT as SOURCE_MANIFESTS, storage

REV = "0ae4426085d250787f96d5456bc0d30ce5f277d2"
BASE = "https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/resolve/" + REV + "/"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(row, shard):
    dest = storage(row)
    if dest.exists() and sha(dest)==row["sha256"]:
        return
    with pa.memory_map(str(shard)) as src:
        batches = pa.ipc.open_stream(src)
        for _ in range(row["batch"]+1):
            b = batches.read_next_batch()
        i = row["row"]
        assert b["sim_id"][i].as_py()==row["file"]
        nt, h, w = row["shape"]
        arr = np.empty((2, nt, 32, 64), np.float32)
        for component,key in enumerate(("u","v")):
            raw = np.frombuffer(b[key][i].as_buffer(),"<f4").reshape(nt,h,w)
            for t in range(0,nt,100):
                x = torch.from_numpy(raw[t:t+100].copy())[None]
                arr[component,t:t+100] = torch.nn.functional.interpolate(x, size=(32,64), mode="area")[0].numpy()
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".npy", delete=False)
    name = Path(tmp.name)
    try:
        with tmp:
            np.save(tmp, arr)
        if sha(name)!=row["sha256"]:
            raise ValueError(f"Pooled array digest differs: {dest.name}")
        name.replace(dest)
    finally:
        name.unlink(missing_ok=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("roles",nargs="+",choices=("forced_fit","forced_dev","forced_test"))
    p.add_argument("--shards",type=Path,default=Path("shards"))
    p.add_argument("--file",help="Prepare just one public trajectory")
    a=p.parse_args()
    torch.set_num_threads(2)
    groups={}
    history = Path(__file__).parent / "results" / "record_history.csv"
    with history.open() as stream:
        objects = {(r["domain"], r["kind"], r["file"]): r for r in csv.DictReader(stream)}
    for tag in a.roles:
        for row in json.loads((SOURCE_MANIFESTS / f"data_{tag}.json").read_text()):
            if a.file is None or a.file==row["file"]:
                entry = objects[row["domain"], row["kind"], row["file"]]
                row["object_sha256"] = entry["object_sha256"]
                groups.setdefault(entry["object"], []).append(row)
    if not groups: p.error("no matching records")
    for name,rows in groups.items():
        obj=a.shards/name
        if not obj.is_file():
            obj.parent.mkdir(exist_ok=True,parents=True)
            tmp=obj.with_suffix(".partial")
            with requests.get(BASE+name,stream=True,timeout=(30,180)) as r, tmp.open("wb") as f:
                r.raise_for_status()
                for chunk in r.iter_content(4<<20): f.write(chunk)
            if sha(tmp)!=rows[0]["object_sha256"]:raise ValueError(name)
            tmp.replace(obj)
        elif sha(obj)!=rows[0]["object_sha256"]:raise ValueError(name)
        for row in rows:prepare(row,obj)
