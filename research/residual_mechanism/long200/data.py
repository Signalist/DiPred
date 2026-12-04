import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from research.simpleres_regression.data import RAW, ROOT
from research.residual_20to20.data import roles,digest
from research.structured_residual.core import Native
from ..common import OUT,write_json

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"protocol.json").read_text())
LONG=OUT/"long200"
LONG.mkdir(exist_ok=True)
CACHE=ROOT/".cache/residual-mechanism/long200"


def records(role):
    if role!="confirmation":
        return roles()[role]
    registry=json.loads((ROOT/"metadata/manifest.json").read_text())["files"]
    return sorted(registry["test"]+registry["calibration"],key=lambda r:r["file"])


@torch.no_grad()
def native_path(native,h):
    windows=[]
    for _ in range(10):
        h=native(h.contiguous())
        windows.append(h)
    return torch.stack(windows,1)


def get(role):
    CACHE.mkdir(exist_ok=True,parents=True)
    path=CACHE/f"{role}.pt"
    receipt=LONG/f"sources-{role}.json"
    if not path.exists():
        native=Native()
        sources=[]
        xs=[]
        for r in records(role):
            starts=np.linspace(0,r["frames"]-220,8).round().astype(int) if role=="fit" else C["registered_starts"]
            with h5py.File(RAW/r["file"]) as f:
                a=np.stack([f[k][:,::2,::2] for k in ("u","v")]).astype(np.float32)
            assert hashlib.sha256(a[:,:200].tobytes()).hexdigest()==r["sha256_first200"]
            for start in starts:
                x=np.ascontiguousarray(a[:,start:start+220])
                assert x.shape==(2,220,32,64) and np.isfinite(x).all()
                xs.append(torch.from_numpy(x))
                sources.append(dict(r,start=int(start),sha256=hashlib.sha256(x.tobytes()).hexdigest()))
        x=torch.stack(xs)
        h=x[:,:,:20].contiguous()
        b=torch.cat([native_path(native,part.cuda()).cpu() for part in h.split(12)])
        y=x[:,:,20:].unflatten(2,(10,20)).transpose(1,2).contiguous()
        tmp=path.with_suffix(".tmp")
        torch.save((h,b,y),tmp)
        tmp.replace(path)
        source_info=dict(cases=sources,sha256=digest(path),native=native.provenance())
        if receipt.exists():
            published=json.loads(receipt.read_text())
            assert sources==published["cases"]
            assert published["native"]["checkpoint_sha256"]==source_info["native"]["checkpoint_sha256"]
            assert source_info["sha256"]==published["sha256"] or all(
                hashlib.sha256(v.contiguous().numpy().data).hexdigest()==expected
                for v,expected in zip((h,b,y),published["physical_tensors_sha256"]))
        else:
            source_info["physical_tensors_sha256"]=[hashlib.sha256(v.contiguous().numpy().data).hexdigest() for v in (h,b,y)]
            write_json(receipt,source_info)
    info=json.loads(receipt.read_text())
    fields=torch.load(path,map_location="cpu")
    if digest(path)!=info["sha256"]:
        assert [hashlib.sha256(v.contiguous().numpy().data).hexdigest() for v in fields]==info["physical_tensors_sha256"]
    return (*fields,info["cases"])


if __name__=="__main__":
    for role in ("fit","selection"):
        h,b,y,meta=get(role)
        print(role,h.shape,b.shape,len(meta),flush=True)
