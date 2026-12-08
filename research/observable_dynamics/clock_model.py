"""Reduced-rank dependence of a learned residual operator on feedback age."""
import sys
import time
import numpy as np
import pandas as pd
import torch
from research.temporal_residual.episode import training_fields
from research.temporal_residual.spectral import transform,partition,coefficient
from research.temporal_residual.conditional import invert
from .shared import Shared,Stats
from .common import OUT,WEIGHTS,Native,Forecast,panel


def features(h,s,tile,prior):
    a=h[:,:,-1:]
    return torch.cat([transform(h[:,:,:-1]-a),transform(s-a),transform(tile-s),transform(prior)],-1)


def solve_pooled(stats,mode):
    g=torch.stack([torch.stack(s.stats) for s in stats]) # age, shell, input+output squared
    d=g.shape[-1]-40
    x,y=g[:,:,:d,:d],g[:,:,:d,d:]
    # Normalized source cross-covariance signatures; the first row represents measured inputs.
    xy=y[1:]/(x[1:].diagonal(dim1=-2,dim2=-1).real.clamp_min(1e-12).sqrt()[...,None])
    q=torch.view_as_real(xy).flatten(1)
    q=q/q.norm(dim=1,keepdim=True).clamp_min(1e-12)
    if mode=="age-cosine":
        ages=torch.arange(8,device=g.device,dtype=torch.double)[:,None]+.5
        directions=torch.cos(torch.pi*ages*ages.new_tensor([1,2])/8)
    else:
        centered=q-q.mean(0)
        directions=torch.linalg.eigh(centered@centered.T)[1][:,-2:].flip(1)
    phi=q.new_zeros(9,4)
    phi[:,0]=1
    phi[1:,1]=1
    phi[1:,2:]=directions/directions.square().mean(0).sqrt()
    phi=phi.to(g.dtype)
    gram=torch.einsum("ai,aj,agxy->gixjy",phi,phi,x).flatten(1,2).flatten(2,3)
    cross=torch.einsum("ai,agxy->gixy",phi,y).flatten(1,2)
    w=coefficient(gram,cross,None,.035,0,"predictable").unflatten(1,(4,d))
    return dict(phi=phi.real.float().cpu(),w=w.cfloat().cpu())


class Age(Shared):
    def __init__(self,name,seed,native):
        self.base=Forecast("tile16_phase",seed,native)
        self.g=partition("shell","cuda")
        ck=torch.load(WEIGHTS/f"{name}-{seed}.pt",map_location="cuda")
        self.ck=ck
        self.w=torch.einsum("ar,grio->agio",ck["phi"].cfloat(),ck["w"])

    def issue(self,h,task,b=None):
        if self.pending is not None or self.j>=9: raise RuntimeError("Issue/reveal sequence")
        b,s,p=self.fields(h,b)
        age=self.j if task=="unobserved" else 0
        x=features(h,s,p,self.prior)
        out=p+invert(x@self.w[age,self.g],p)
        if task=="lttta": self.pending=p
        self.j+=1
        return out,b


@torch.inference_mode()
def train(seed,data):
    tic=time.perf_counter()
    net=Shared.__new__(Shared)
    net.base=Forecast("tile16_phase",seed,Native())
    g=partition("shell","cuda")
    h,b,y,_=panel("fit")
    measured=Stats()
    for ids in torch.arange(len(h))[torch.arange(len(h))%29%2==0].split(8):
        x=h[ids];_,s,p=net.fields(x,b[ids])
        measured.add(features(x,s,p,torch.zeros_like(x[:,:,:1])),y[ids]-p)
    blocks=[x.contiguous() for x in data.split(20,2)]
    observed=[]
    for x in blocks[:-1]:
        fields=[net.fields(z) for z in x.split(8)]
        observed.append(tuple(torch.cat(q) for q in zip(*fields)))
    for j in range(1,9):
        h=blocks[j]
        _,s,p=observed[j]
        prev=(h-observed[j-1][2]).mean(2,keepdim=True)
        for ids in torch.arange(len(h)).split(8):
            measured.add(features(h[ids],s[ids],p[ids],prev[ids]),blocks[j+1][ids]-p[ids])
    source_time=time.perf_counter()-tic
    rows=[]
    for dist in ("mixed","teacher"):
        tic=time.perf_counter()
        stats=[measured]
        h=blocks[0]
        # First issued state uses the fit-only measured-context pilot.
        w=measured.solve()[g]
        for j in range(9):
            if j==0:
                _,s,p=observed[j]
            else:
                fields=[net.fields(z.contiguous()) for z in h.split(8)]
                _,s,p=(torch.cat(q) for q in zip(*fields))
            if j:
                current=Stats()
                for ids in torch.arange(len(h)).split(8):
                    x=features(h[ids],s[ids],p[ids],torch.zeros_like(h[ids,:,:1]))
                    current.add(x,blocks[j+1][ids]-p[ids])
                stats.append(current)
                w=current.solve()[g]
            # Stage pilots use direct physical labels; final fit below uses only X'X and X'E.
            corrections=[]
            for ids in torch.arange(len(h)).split(8):
                x=features(h[ids],s[ids],p[ids],torch.zeros_like(h[ids,:,:1]))
                corrections.append(invert(x@w,p[ids]))
            h=p+torch.cat(corrections) if dist=="mixed" else blocks[j+1]
            if not torch.isfinite(h).all(): raise FloatingPointError((dist,j))
        for name in (("age-learned","age-cosine") if dist=="mixed" else ("age-teacher",)):
            ck=solve_pooled(stats,name)
            if not torch.isfinite(ck["w"]).all(): raise FloatingPointError(name)
            torch.save(ck,WEIGHTS/f"{name}-{seed}.pt")
            rows.append(dict(name=name,seed=seed,source_seconds=source_time,collection_fit_seconds=time.perf_counter()-tic,
              long_origins=len(data),measured_short=615,measured_followup=8*len(data),free_updates=8*len(data)))
        print(seed,dist,rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(OUT/f"age-fit-{seed}.csv",index=False)


if __name__=="__main__":
    data=training_fields().unflatten(0,(-1,5))[:,[1,3]].flatten(0,1)
    for seed in map(int,sys.argv[1:]): train(seed,data)
