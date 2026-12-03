"""20 observed frames, ten frozen forecast blocks, no future observation feedback."""
import argparse
import h5py
import numpy as np
import torch
from .panels import RAW, CACHE, array_hash
from .train import HERE, OUT, DEVICE, setup
from research.dy_state.common import dataset
from research.dy_residual.data import digest, read_json, save_json
from research.structured_residual.core import Native
from research.residual_20to20.data import predict_native

LONG=read_json(HERE/"long_protocol.json")


@torch.no_grad()
def build(role):
    if role=="assessment":
        assert read_json(OUT/"long-freeze.json")["protocol"]==digest(HERE/"long_protocol.json")
    (hh,bb,yy),original=dataset("cross",role)
    native=Native(device=DEVICE)
    batches=[]
    cases=[]
    for i,c in enumerate(original):
        s=c["start"]
        if s not in LONG[role+"_starts"]:
            continue
        with h5py.File(RAW/c["file"]) as f:
            raw=torch.from_numpy(np.stack([f[ch][s:s+220,::2,::2] for ch in ("u","v")]).astype("f4"))
        assert raw.shape==(2,220,32,64) and raw.isfinite().all()
        assert torch.equal(raw[:,:20],hh[i]) and torch.equal(raw[:,20:40],yy[i])
        cases.append(dict(file=c["file"],group=c["group"],start=s,slice_sha256=array_hash(raw)))
        batches.append((i,raw[:,20:]))
    ids=[i for i,_ in batches]
    h=hh[ids]
    y=torch.stack([v for _,v in batches])
    b=[bb[ids].to(DEVICE)]
    for _ in range(9):
        b.append(predict_native(native,b[-1].contiguous()))
    base=torch.cat(b,dim=2).cpu()
    CACHE.mkdir(exist_ok=True,parents=True)
    path=CACHE/f"long-{role}.pt"
    torch.save((h,base,y),path)
    save_json(OUT/f"long-{role}-cache.json",dict(cases=cases,sha256=digest(path),
        prefix_sha256=array_hash(bb[ids]),base_sha256=array_hash(base),extra_native_batches=native.calls,
        backbone=native.provenance()["checkpoint_sha256"]))
    print("cached 200 leads",role,len(h),"windows",len({c["file"] for c in cases}),"trajectories",flush=True)


def load(role):
    p=CACHE/f"long-{role}.pt"
    r=read_json(OUT/f"long-{role}-cache.json")
    assert digest(p)==r["sha256"]
    return torch.load(p,map_location="cpu"),r["cases"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("roles",nargs="+",choices=["fit","selection","assessment"])
    args=p.parse_args()
    setup()
    for role in args.roles:
        build(role)
