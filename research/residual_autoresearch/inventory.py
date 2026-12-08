"""Inventory metadata, workspace use and parameter counts for every scored legal model."""
import json
from datetime import datetime
import pandas as pd
import numpy as np
import torch
from research.observable_dynamics.budget import parameters
from research.temporal_residual.data import SIMPLE
from .record import OUT,HERE,CACHE,sha,write


def main():
    rows=[]
    simple_dim=sum(v.numel() for v in torch.load(SIMPLE/"extended-distributed-42.pt",map_location="cpu")["model"].values())
    for p in sorted((OUT/"legal").glob("calibration_*.npz")):
        _,task,kind,seed,steps=p.stem.split("_")
        if seed!="271":continue
        with np.load(p) as z:extra=int(z["params"])
        reference="simple" if kind.startswith("S-") else ("episode_plain" if task=="unobserved" else "spectral-plain")
        _,base=parameters(reference,simple_dim)
        rows.append(dict(task=task,method=kind+"-"+steps,base=reference,base_params=base,new_params=extra,total=base+extra,
            calls=17 if kind.startswith("V-") else (1 if task=="short" else 9)))
    pd.DataFrame(rows).to_csv(OUT/"capacity.csv",index=False)
    events=[json.loads(l) for l in (OUT/"ledger.jsonl").read_text().splitlines()]
    finishes=[l for l in events if l["event"]=="finish"]
    gpu=sum(v["seconds"] for v in finishes);calls=sum(v.get("calls",0) for v in events if v["event"] in ("finish","accounting"))
    size=sum(f.stat().st_size for d in (HERE,CACHE) for f in d.rglob("*") if f.is_file())
    assert gpu<6000 and calls<=45000 and size<8*2**30
    timestamps=[datetime.fromisoformat(v["utc"]) for v in events if v["event"] in ("start","finish")]
    elapsed=(max(timestamps)-min(timestamps)).total_seconds()
    args=dict(elapsed_first_to_last_gpu_event_seconds=elapsed,event_seconds=gpu,batched_native_calls=calls,new_bytes_at_inventory=size,
        events=len(finishes),seeds=[271,811,1601],simple_seeds=[42,7,109],external_api_calls=0,
        cuda="One local A100-SXM4-80GB",time_scope="Measured per event. Data loading outside events and Python startup excluded. Latency includes CUDA synchronization.")
    write(OUT/"resources.json",args)
    records=[]
    for folder in ("models","legal","oracle","reference"):
        for item in sorted((OUT/folder).glob("*")):
            if item.is_file():
                records.append(dict(path=str(item.relative_to(HERE)),sha256=sha(item),bytes=item.stat().st_size))
    pd.DataFrame(records).to_csv(OUT/"artifact-hashes.csv",index=False)


if __name__=="__main__":main()
