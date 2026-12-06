"""Bind legal decoder-stage outputs to existing source windows and an X-only center."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import pandas as pd
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
SCOPE=HERE.parent
DIFF=SCOPE/"differential_residual"
sys.path.insert(0,str(DIFF))
from differential_data import prepare as differential, TRAIN, VALID, bundle, stream, device, file_hash
from differential_data import scale_history, to_leads
from differential_model import DefectField, kinematics
from state_data import Native, CHECKPOINT, acquire, unpack, digest
from fit_state import load_split, WEIGHTS

CACHE=Path(os.getenv("DIPRED_STAGE_FIELD_CACHE","/tmp/dipred-stage-field-v1"))
H_FILE=DIFF/"history_42_1800.pt"
AMP=torch.float16


def packets(f, native_sd, scale):
    """Extract only the registered two channels from each of three denoiser passes."""
    if f.shape[-1]!=320:
        raise ValueError("Expected ten packed fields from the frozen native adapter")
    stages=[unpack(f[...,32*k:32*(k+1)].contiguous()) for k in range(4,10)]
    p0,c0=stages[-2:]
    norm=native_sd / scale
    x=torch.stack([torch.cat(((p-p0)*norm,c*norm,(c-c0)*norm),1)
                   for p,c in zip(stages[::2],stages[1::2])],2)
    n,channels,stages,leads,h,w=x.shape
    x=x.permute(0,3,2,1,4,5)
    return F.avg_pool2d(x.reshape(-1,channels,h,w),2).reshape(n,leads,stages,channels,h//2,w//2).asinh().half()


def q_patch(x,v,center,scale):
    """Common strong-direct channels plus the actual fixed output center."""
    last=x[:,:,-1:]
    def differences(a):
        return torch.cat((a[:,:,:1]-last,a.diff(dim=2)),2)
    return torch.cat([to_leads(((v-last)/scale).asinh()),to_leads((differences(v)/scale).asinh()),
                      to_leads(((center-last)/scale).asinh()),to_leads((differences(center)/scale).asinh()),
                      to_leads(kinematics((center-last)/scale).asinh())],2).half()


def refill(q, patch, history=False):
    qp=q.clone()
    if not history:
        qp[:,:,8:10]=patch[:,:,:2]
        qp[:,:,22:24]=patch[:,:,2:4]
    qp[:,:,32:38]=patch[:,:,4:]
    return qp


def history_endpoint():
    point=DefectField("history").cuda().eval().requires_grad_(False)
    record=torch.load(H_FILE,map_location="cpu")
    assert (record["arm"],record["seed"],record["budget"]) == ("history",42,1800)
    point.load_state_dict(record["weights"])
    return point


def locked_role(role):
    names=[Path(__file__), DIFF/f"{role}_identity.json",H_FILE,DIFF/"differential_data.py",
           DIFF/"differential_model.py",Path(sys.modules["state_data"].__file__),CHECKPOINT,
           WEIGHTS/"normalization.pt",WEIGHTS/"direct_long_42_best.pt"]
    return {str(p.name):file_hash(p) for p in names}


@torch.inference_mode()
def prepare(role):
    CACHE.mkdir(exist_ok=True,parents=True)
    source=differential(role)
    info=locked_role(role)
    key=hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:20]
    path=CACHE/f"{role}_{key}.pt"
    if path.exists():
        data=torch.load(path,map_location="cpu")
        assert data["identity"]==info and data["meta"]==source["meta"]
        return source,data
    device()
    native=Native()
    fixed=history_endpoint()
    issued=bundle(role)
    xx,_,yy=issued["data"]
    entries={k:[] for k in ("stage","patch","center")}
    receipts=[]
    saved=load_split(role) if role in ("fit","source_selection") else None
    if saved is not None:
        assert torch.equal(saved["x"],xx) and torch.equal(saved["y"],yy)
        assert [(r["file"],r["origin"]) for r in saved["rows"]]==[(r["file"],r["origin"]) for r in issued["rows"]]
    pos=0
    replay_steps=0
    for raw,rows in stream(role):
        count=len(rows)
        rsl=slice(pos,pos+count)
        assert issued["rows"][rsl]==rows==source["meta"][rsl]
        assert torch.equal(raw["x"],xx[rsl]) and torch.equal(raw["y"],yy[rsl])
        for c in range(0,count,8):
            stop=min(c+8,count)
            sel=slice(pos+c,pos+stop)
            x=raw["x"][c:stop].cuda().contiguous()
            b,v=[raw[k][c:stop].cuda() for k in ("b","v")]
            fetched=0
            if saved is None:
                b_replay,f,_,fetched=acquire(native,x)
                replay_steps+=fetched
                assert fetched==4*len(x)
                difference=(b_replay-b).abs().flatten(1).max(1).values
                assert torch.allclose(b,b_replay,rtol=2e-3,atol=2e-5),(role,difference.max().item())
            else:
                assert torch.equal(saved["b"][sel],raw["b"][c:stop])
                f=saved["f"][sel].cuda()
                difference=torch.zeros(len(x),device=x.device)
            h,back,issue,initial,scale=[source[k][sel].cuda().float()
                                        for k in ("hist","memory","history_issue","history","scale")]
            with torch.autocast(device_type="cuda",dtype=AMP):
                center=fixed(h,back,issue,initial,scale)
            stage=packets(f,native.std,scale)
            extra=q_patch(x,v,center,scale)
            for k,g in zip(entries,(stage,extra,center)):
                assert torch.isfinite(g).all(),k
                entries[k].append(g.cpu())
            for i,row in enumerate(rows[c:stop]):
                receipts.append(dict(row,role=role,replay_max=float(difference[i]),x_sha=digest(x[i]),
                                     physical_native_sha=digest(b[i]),stage_sha=digest(stage[i]),
                                     feature_origin="archived" if saved is not None else "single_fixed_replay"))
        pos+=count
    assert pos==len(xx)==len(source["meta"])
    data=dict(identity=info,meta=source["meta"],**{k:torch.cat(v) for k,v in entries.items()})
    tmp=path.with_suffix(f".{os.getpid()}.part")
    torch.save(data,tmp)
    tmp.replace(path)
    pd.DataFrame(receipts).to_csv(HERE/f"{role}_stage_receipt.csv.gz",index=False)
    record=dict(role=role,windows=pos,center="X-only 42 / 1800",
                native_replay_denoises=replay_steps,max_replay=max(x["replay_max"] for x in receipts),
                cache=path.name,sha=file_hash(path),identity=info)
    (HERE/f"{role}_identity.json").write_text(json.dumps(record,indent=2)+"\n")
    print(role,pos,replay_steps,record["max_replay"],flush=True)
    return source,data


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("roles",nargs="+",choices=TRAIN+VALID)
    args=a.parse_args()
    for role in args.roles:
        prepare(role)
