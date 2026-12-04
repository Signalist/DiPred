"""Physically contiguous, refreshed frozen-backbone forecasts with issue-time receipts."""
import sys,time
from pathlib import Path
import h5py
import numpy as np
import torch
from research.residual_mechanism.panels import RAW,array_hash
from research.residual_mechanism.train import setup,sync,DEVICE
from research.dy_residual.data import read_json,save_json,digest
from research.structured_residual.core import Native
HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
CACHE=HERE.parents[1]/".cache/revealed-residual"
CFG=read_json(HERE/"protocol.json")


def rows(role):
    return read_json(OUT/(role+"-cache.json"))["files"]


def load(row):
    p=CACHE/(row["file"]+".pt")
    assert digest(p)==row["cache_sha256"]
    return torch.load(p,map_location="cpu")


@torch.inference_mode()
def build(role):
    if role=="assessment":
        from .study import validate_freeze
        validate_freeze()
    native=Native(device=DEVICE)
    records=read_json(HERE.parent/"dy_residual/results"/("cache-"+role+".json"))["cases"]
    seen=set();files=[]
    CACHE.mkdir(parents=True,exist_ok=True)
    for row in records:
        name=row["file"]
        if name in seen:
            continue
        seen.add(name)
        with h5py.File(RAW/name) as f:
            count=len(f["t"])//20
            times=np.asarray(f["t"][:count*20])
            assert np.allclose(np.diff(times),.02,atol=3e-6)
            v=np.stack([f[ch][:20*count,::2,::2] for ch in ("u","v")],1)
        x=torch.from_numpy(v.astype("f4")).reshape(count,20,2,32,64).transpose(1,2).contiguous()
        assert x.isfinite().all()
        sync();t=time.perf_counter()
        b=torch.cat([native(h.to(DEVICE)).cpu() for h in x[:-1].split(8)])
        elapsed=time.perf_counter()-t
        path=CACHE/(name+".pt")
        torch.save((x,b),path)
        issues=[dict(round=j+1,start=20*j,issue_frame=20*j+19,issue_time=float(times[20*j+19]),
                     reveal_time=float(times[20*j+39]),h=array_hash(x[j]),b=array_hash(b[j]),y=array_hash(x[j+1])) for j in range(len(b))]
        files.append(dict(file=name,group=row["group"],fingerprint=row["sha256_first200"],cache_sha256=digest(path),
                          issues=issues,seconds=elapsed,frames=row["frames"],discard_tail=row["frames"]-20*count))
    save_json(OUT/(role+"-cache.json"),dict(files=files,native=native.provenance()))
    print(role,len(files),sum(len(r["issues"]) for r in files),flush=True)


if __name__=="__main__":
    setup()
    for role in sys.argv[1:]:
        build(role)
