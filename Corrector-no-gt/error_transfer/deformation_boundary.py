"""Separate spatial transfer of an observed parent displacement from direct access to the child's error."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT,Native,sha
from .data import ROOT,Episodes,groups
from .deformation_continuity import grid
from .field_warp import warp
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE

TAG="deformation_boundary"
R=ROOT/"results"
WINDOWS=(20,60,100,160)
STEPS=48
BOUND=1.5


def apply_shift(field, displacement):
    return warp(field,displacement.expand(-1,-1,field.size(2),-1,-1))


def calibrate(p,y,mode,parity):
    """Fit a displacement, or same-size additive field, on half the grid."""
    lattice=p.new_zeros(len(p),2,1,4,8,requires_grad=True)
    opt=torch.optim.Adam([lattice],lr=.14)
    j,k=torch.meshgrid(torch.arange(p.shape[-2],device=p.device),
                       torch.arange(p.shape[-1],device=p.device),indexing="ij")
    pixels=(j+k)%2==parity
    mask=lambda x:(x-y)[:,:,:,pixels].square().mean((1,2,3))
    best=mask(p).detach();chosen=lattice.detach().clone()
    for i in range(STEPS+1):
        a=grid(lattice.tanh(),p.shape[-2:])
        out=apply_shift(p,BOUND*a) if mode=="warp" else p+4*SCALE*a
        l=mask(out)
        with torch.no_grad():
            new=l<best
            chosen=torch.where(new[:,None,None,None,None],lattice.detach(),chosen)
            best=torch.minimum(l,best)
        if i<STEPS:
            opt.zero_grad(set_to_none=True);(l.sum()/SCALE**2).backward();opt.step()
    return grid(chosen.tanh(),p.shape[-2:])*(BOUND if mode=="warp" else 4*SCALE)


@torch.inference_mode()
def stock(native,pool,ds,batch):
    seq=ds.load(batch,200);h=seq[:,:,:20].contiguous();pack=[]
    for t in range(0,200,20):
        p=native(h)
        h=(p+SCALE*pool((h-native.mean)/native.std,(p-native.mean)/native.std)).contiguous()
        pack.append((h,seq[:,:,20+t:40+t]))
    return tuple(torch.cat([pack[t//20+delta][col] for t in WINDOWS],0).clone()
                 for delta in (-1,0) for col in (0,1))


def evaluate(q_parent,y_parent,q_next,y_next,parity):
    past,known=q_parent[:,:,-5:],y_parent[:,:,-5:]
    current,target=q_next[:,:,:5],y_next[:,:,:5]
    # Align the old forecast to the new forecast using fields already issued by the same policy.
    # A positive shift means the old field is read at x+shift for the new grid location x.
    u=calibrate(past.mean(2,keepdim=True),current.mean(2,keepdim=True),"warp",parity)
    d=calibrate(past,known,"warp",parity)
    a=calibrate(past,known,"additive",parity)
    exact=calibrate(current,target,"warp",parity)
    transported=warp(d,u)
    flipped=warp(d,-u)
    # Terminal parent alignment is fixed while the child is scored.
    versions={"parent":apply_shift(current,d),"transported":apply_shift(current,transported),
              "opposite_transport":apply_shift(current,flipped),"additive_parent":current+a,
              "additive_transported":current+warp(a,u),"child_local_oracle":apply_shift(current,exact),
              "symmetric_transport":.5*(apply_shift(current,transported)+apply_shift(current,-transported))}
    j,k=torch.meshgrid(torch.arange(32,device=current.device),torch.arange(64,device=current.device),indexing="ij")
    score=((j+k)%2!=parity)&(j>=2)&(j<30)&(k>=2)&(k<62)
    def mse(x):return (x-target)[:,:,:,score].square().mean((1,2,3))
    def difference(x):return (x-target).diff(dim=2)[:,:,:,score].square().mean((1,2,3))
    kind={}
    for arm,v in versions.items():
        kind[arm]=dict(mse=mse(v).tolist(),base=mse(current).tolist(),delta=difference(v).tolist(),
                       delta_base=difference(current).tolist(),flow_rms=u.square().sum(1).mean((1,2,3)).sqrt().tolist())
    return kind


def screen(native,ds,seed,role):
    pool,digest=load("long_pool_fixed",seed,native);pool.requires_grad_(False)
    cases=ds.cases(200,role,seed)
    if role=="fit":cases=cases[(0 if seed==42 else 1)::4]
    parity=0 if seed==42 else 1
    start=perf_counter();rows=[];calls=[]
    def count(_,args):
        if len(calls)%4==0:assert args[0].count_nonzero()==0
        calls.append(int(args[1][0]))
    token=native.net.net.register_forward_pre_hook(count)
    try:
        for batch in groups(cases,4):
            calls.clear()
            fields=stock(native,pool,ds,batch)
            assert calls==[99,66,33,0]*10
            fields=[f.clone() for f in fields]
            scores=evaluate(*fields,parity)
            key=[(t,r) for t in WINDOWS for r in batch]
            for arm,cols in scores.items():
                for i,(t,case) in enumerate(key):
                    rows.append(dict(seed=seed,role=role,file=case["file"],origin=case["start"],condition=case["re"],
                                     t=t,arm=arm,**{k:v[i] for k,v in cols.items()}))
    finally:token.remove()
    stem=R/f"{TAG}_{role}_{seed}"
    pd.DataFrame(rows).to_csv(str(stem)+"_fields.csv.gz",index=False)
    cfg=dict(seed=seed,role=role,cases=cases,windows=WINDOWS,calls=len(cases)*40,backbone=sha(CHECKPOINT),
             source=sha(Path(__file__)),weights=digest,seconds=perf_counter()-start)
    Path(str(stem)+"_manifest.json").write_text(json.dumps(cfg,indent=2)+"\n")
    print(seed,role,len(cases),round(cfg["seconds"],2),flush=True)


def summary():
    x=pd.concat([pd.read_csv(R/f"{TAG}_{r}_{s}_fields.csv.gz") for r in ("fit","dev") for s in (42,7)])
    keys=["role","seed","arm","condition","file"]
    rows=[]
    for t in (0,*WINDOWS):
        d=x if t==0 else x[x.t==t]
        values=d.groupby(keys).mean(numeric_only=True).groupby(keys[:-1]).mean()
        for (role,seed,a),f in values.groupby(level=[0,1,2]):
            f=f.droplevel([0,1,2])
            for c,v in [("equal_Re",f.mean()),*f.iterrows()]:
                rows.append(dict(role=role,seed=seed,t=t,arm=a,condition=c,mse=v.mse,base=v.base,
                                 gain_pct=100*(1-v.mse/v.base),change_gain_pct=100*(1-v.delta/v.delta_base),
                                 flow_rms=v.flow_rms))
    report=pd.DataFrame(rows);report.to_csv(R/f"{TAG}_summary.csv",index=False)
    print(report.query('role=="dev" and condition=="equal_Re" and t==0')[
        ["seed","arm","gain_pct","change_gain_pct"]].round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=["screen","summary"]);a=p.parse_args()
    if a.task=="summary":summary()
    else:
        n=Native()
        for role in ("fit","dev"):
            ds=Episodes("dipred",role)
            for seed in (42,7):screen(n,ds,seed,role)
