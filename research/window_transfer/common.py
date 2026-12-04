"""Shared physical streams, archived heads and immutable per-file clocks."""
from pathlib import Path
import numpy as np
import torch
from research.horizon_scale import data
from research.horizon_scale.evaluate import restore
from research.horizon_scale.train import delta as old_delta
from research.horizon_scale.model import patches,fields
from research.horizon_scale.data import DEVICE,read_json,save_json,digest,array_hash,setup,sync

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
CACHE=data.CACHE.parent/'window-transfer'
L=200
N=10
SEEDS=(42,7,109)
DT=.02


def old_model(arm,seed):
    return restore(data.OUT/'C'/'200'/arm/str(seed)).requires_grad_(False)


def flat(x):
    return x.transpose(1,2).flatten(2,3)


def blocked(x):
    return x.reshape(len(x),2,N,20,32,64).transpose(1,2)


def stream(role):
    if role=='long':
        from .panels import load
        return load()
    (h,b,y),ids,prev=data.get(role,L,True)
    t0={r['file']:r['t0'] for r in data.files(role)}
    clock=h.new_tensor([t0[r[0]]+(r[2]+19)*DT for r in ids])
    return (h,b,y),ids,prev,clock


def frozen(h,b,seed):
    net=old_model('direct0',seed)
    with torch.no_grad():
        # Match the published single-issue execution, including BF16 kernels.
        return torch.cat([old_delta(net,h[i:i+1],b[i:i+1]) for i in range(len(b))])


def inputs(h,b,y,prev,clock):
    # Copy labeled values only from strictly preceding, complete issues.
    valid=prev>=0
    hist_b=torch.zeros_like(b);hist_y=torch.zeros_like(b)
    src=prev[valid]
    hist_b[valid]=b[src]
    hist_y[valid]=y[src]
    old_time=clock.clone()
    old_time[valid]=clock[src]
    assert torch.allclose(clock[valid]-old_time[valid],torch.full_like(clock[valid],L*DT),atol=2e-5)
    return h,b,hist_b,hist_y-hist_b,valid,torch.stack((old_time,clock),1)


def gpu_hash(t):
    return array_hash(t.detach().cpu())
