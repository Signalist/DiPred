"""Fit geometric alignment on earlier frames and score untouched later velocity fields."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from flow import CHECKPOINT, Native, sha
from .data import ROOT, Episodes, groups
from .field_warp import warp
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE

TAG = "deformation_continuity"
R = ROOT/"results"
WINDOWS = (20, 60, 100, 160)
MODES = ("warp_trend", "add_trend", "warp_shared", "add_shared", "warp_interleaved", "add_interleaved")
STEPS = 56


def grid(z, size):
    a,b,t,ny,nx = z.shape
    return F.interpolate(z.transpose(1,2).reshape(a*t,b,ny,nx), size=size, mode="bilinear",
                         align_corners=True).reshape(a,t,b,*size).transpose(1,2)


def coefficients(lattice,mode,length):
    if mode.endswith("_shared"):
        times = torch.zeros(length,device=lattice.device)
    elif mode.endswith("_interleaved"):
        times = torch.arange(length,device=lattice.device)//5
    else:
        # Two anchors at the early quarter means; extrapolate at half the fitted slope.
        times = (torch.arange(length,device=lattice.device)-2)/5
        times = torch.where(times<=1,times,1+.5*(times-1))
    return lattice[:,:,:1]+(lattice[:,:,1:2]-lattice[:,:,:1])*times[None,None,:,None,None]


def render(p, lattice, mode, bound):
    if mode.endswith("_interleaved"):
        values=lattice.repeat_interleave(5,dim=2)
    elif lattice.size(2)==1:
        values=lattice.expand(-1,-1,p.size(2),-1,-1)
    else:
        values=coefficients(lattice,mode,p.size(2))
    latent=grid(values.tanh(),p.shape[-2:])
    if mode.startswith("warp"):
        move=bound*latent
        return warp(p,move),move
    return p+4*SCALE*latent,None


def measure(p,y,mode,parity,bound):
    t,j,k=torch.meshgrid(*(torch.arange(s,device=p.device) for s in p.shape[-3:]),indexing="ij")
    inside=(j>=2)&(j<30)&(k>=2)&(k<62)
    check=(j+k)%2==parity
    use=((t>=10)&(t%2==0) if mode.endswith("_interleaved") else (t<10)) & check
    test=(t>=10)&(t%2==1)&~check
    assert not (use&test).any()
    dyn=lambda x:x.diff(dim=2).square()
    lattice=p.new_zeros(len(p),2,1 if mode.endswith("_shared") else (4 if mode.endswith("_interleaved") else 2),4,8)
    lattice.requires_grad_()
    opt=torch.optim.Adam([lattice],lr=.12)
    fit=lambda v:(v-y).square()[:,:,use].mean((1,2))
    best=fit(p).detach();position=lattice.detach().clone()
    for i in range(STEPS+1):
        out,_=render(p,lattice,mode,bound)
        loss=fit(out)
        with torch.no_grad():
            improve=loss<best
            position=torch.where(improve[:,None,None,None,None],lattice.detach(),position)
            best=torch.minimum(best,loss)
        if i!=STEPS:
            opt.zero_grad(set_to_none=True)
            (loss.sum()/SCALE**2).backward()
            opt.step()
    with torch.no_grad():
        out,move=render(p,position,mode,bound)
        fit_mse=fit(out)
        assert (fit_mse<=fit(p)+1e-8).all()
        def levels(field,mask=test):return (field-y).square()[:,:,mask].mean((1,2))
        def changes(field):return dyn((field-y)[:,:,11::2])[:,:,:,2:-2,2:-2][:,:,:,~check[0,2:-2,2:-2]].mean((1,2,3))
        numbers=dict(fit_base=fit(p),fit_mse=fit_mse,mse=levels(out),base=levels(p),
                     inside_mse=levels(out,test&inside),inside_base=levels(p,test&inside),
                     change_mse=changes(out),change_base=changes(p))
        if move is not None:
            reverse=warp(p,-move)
            numbers.update(reverse_mse=levels(reverse),symmetric_mse=levels((out+reverse)*.5),
                           shift_px=move.square().sum(1).mean((1,2,3)).sqrt(),
                           shift_change_px=move.diff(dim=2).square().sum(1).mean((1,2,3)).sqrt())
        return {name:x.tolist() for name,x in numbers.items()}


@torch.no_grad()
def predictions(native,net,ds,batch):
    seq=ds.load(batch,200);p=[];q=[];y=[]
    h=seq[:,:,:20].contiguous()
    for t in range(0,200,20):
        b=native(h)
        h=(b+SCALE*net((h-native.mean)/native.std,(b-native.mean)/native.std)).contiguous()
        if t in WINDOWS:
            p.append(b);q.append(h);y.append(seq[:,:,20+t:40+t])
    return torch.cat(p),torch.cat(q),torch.cat(y)


def screen(native,ds,seed,role):
    net,weight=load("long_pool_fixed",seed,native);net.requires_grad_(False)
    stem=f"{TAG}_{role}_{seed}"
    start=perf_counter()
    if role=="fit":
        # Two disjoint groups of starts across the two source repeats.
        cases=ds.cases(200,role,seed)[(0 if seed==42 else 1)::4]
    else:
        cases=ds.cases(200,role,seed)
    rows=[];trace=[]
    def calls(_,args):
        if len(trace)%4==0:assert not args[0].count_nonzero()
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(calls)
    try:
        for ix,batch in enumerate(groups(cases,4)):
            trace.clear()
            point,q,y=predictions(native,net,ds,batch)
            assert trace==[99,66,33,0]*10
            labels=[(r,t) for t in WINDOWS for r in batch]
            for base,forecast in (("pool_fixed",q),("native",point)):
                for arm in MODES:
                    data=measure(forecast,y,arm,0 if seed==42 else 1,1.5)
                    for i,(c,t) in enumerate(labels):
                        rows.append(dict(seed=seed,arm=arm,forecast=base,file=c["file"],origin=c["start"],
                                         condition=c["re"],t=t,**{k:v[i] for k,v in data.items()}))
            if ix%4==0:print(role,seed,ix,round(perf_counter()-start,1),flush=True)
    finally:hook.remove()
    d=pd.DataFrame(rows)
    d.to_csv(R/f"{stem}_fields.csv.gz",index=False)
    cfg=dict(seed=seed,role=role,source=sha(Path(__file__)),warp=sha(ROOT/"field_warp.py"),backbone=sha(CHECKPOINT),
             weights=weight,windows=list(WINDOWS),optimizer="Adam 0.12",steps=STEPS,limit_pixels=1.5,
             origins=len(cases),denoiser_sample_calls=40*len(cases),seconds=perf_counter()-start,cases=cases)
    (R/f"{stem}_manifest.json").write_text(json.dumps(cfg,indent=2)+"\n")


def summary():
    keys=["role","seed","forecast","arm","condition","file"]
    d=pd.concat([pd.read_csv(R/f"{TAG}_{role}_{seed}_fields.csv.gz").assign(role=role)
                 for role in ("fit","dev") for seed in (42,7)])
    assert not d.duplicated(keys+["origin","t"]).any()
    rows=[]
    for t in (0,*WINDOWS):
        x=d if t==0 else d[d.t==t]
        per=x.groupby(keys).mean(numeric_only=True).groupby(keys[:-1]).mean()
        for (role,seed,base,mode),z in per.groupby(level=[0,1,2,3]):
            z=z.droplevel([0,1,2,3])
            for cond,v in [("equal_Re",z.mean()),*z.iterrows()]:
                rows.append(dict(role=role,seed=seed,forecast=base,arm=mode,condition=cond,t=t,
                    gain_pct=100*(1-v.mse/v.base),inside_gain_pct=100*(1-v.inside_mse/v.inside_base),
                    fit_gain_pct=100*(1-v.fit_mse/v.fit_base),change_gain_pct=100*(1-v.change_mse/v.change_base),
                    direction_pp=100*(v.get("symmetric_mse",np.nan)-v.mse)/v.base,shift_px=v.get("shift_px"),
                    shift_change_px=v.get("shift_change_px"),mse=v.mse,change_mse=v.change_mse))
    frame=pd.DataFrame(rows);frame.to_csv(R/f"{TAG}_summary.csv",index=False)
    print(frame.query('forecast=="pool_fixed" and condition=="equal_Re" and t==0')[
        ["role","seed","arm","gain_pct","change_gain_pct","direction_pp","fit_gain_pct"]].round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=["screen","summary"])
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7]);a=p.parse_args()
    if a.task=="summary":summary()
    else:
        native=Native()
        for role in ("fit","dev"):
            ds=Episodes("dipred",role)
            for seed in a.seeds:screen(native,ds,seed,role)
