"""Use offline diffusion perturbations to propagate a signed error state on one issued path."""
import argparse
import time

import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .joint_diffusion_probe import conditional_operator, tile, untile
from .joint_window_response import operator
from .metrics import record
from .refinement_response import Path as Strong, seeds_for
from .vorticity_defect import VorticityDefect
from wake_audit.evaluate import configure

MODES=("paired","relabel","diagonal","reset","initial_only","within_only","boundary_only","empirical","smooth","other_draws")
N_FIELDS=8


def asset(mode,seed):
    return ROOT/"weights"/f"probability_transport_{mode}_s{seed}.pt"


def kernels(mode):
    repeat=1907 if mode=="other_draws" else 872
    within=torch.load(ROOT/f"weights/joint_probe_k8_n{repeat}.pt",map_location="cuda")["source_correlation"]
    cross=torch.load(ROOT/f"weights/joint_window_response_k8_n{repeat}.pt",map_location="cuda")["shared"]
    if mode=="empirical":
        from .source_error_geometry import ASSET
        raw=torch.load(ASSET,map_location="cuda")
        within,cross=raw["within"],raw["shared"]
    if mode=="smooth":
        t=torch.arange(20,device=within.device)
        lag=t[:,None]-t[None,:]
        within=torch.exp(-lag.abs()/4.).expand_as(within)
        cross=[within,torch.exp(-(20+lag).abs()/4.).expand_as(within)]
    unit=torch.ones_like(within[...,0])
    inside=conditional_operator(within,unit)
    across=operator(cross[0],cross[1],unit,unit)
    if mode=="relabel":
        # An identical change of basis on both axes preserves the singular
        # values, including the total transfer energy, but breaks physical timing.
        perm=torch.randperm(20,generator=torch.Generator().manual_seed(3709)).cuda()
        inside=inside.index_select(-1,perm).index_select(-2,perm)
        across=across.index_select(-1,perm).index_select(-2,perm)
    eye=torch.eye(20,device=across.device)
    if mode in ("diagonal","within_only"):
        across=eye*across
    if mode in ("diagonal","boundary_only"):
        # The leave-one-lead-out within-window operator has exactly zero
        # diagonal. Compare with the marginal field without suppressing its norm.
        inside=eye*inside.square().sum(-1).sqrt().unsqueeze(-1)
    return inside,across


def wave(v):
    return v-v.mean(2,keepdim=True)


def apply(matrix,v):
    sites=tile(v).transpose(2,3)
    return untile((matrix@sites).transpose(2,3))


def directional(delta,anchor):
    axes=(2,3,4)
    delta=wave(delta)
    scale=(delta*anchor).sum(axes,keepdim=True)/anchor.square().sum(axes,keepdim=True).clamp_min(1e-15)
    return delta-scale*anchor


class Transport:
    def __init__(self,mode,kernel=None,base=None):
        self.mode=mode
        self.inside,self.across=kernels(mode) if kernel is None else kernel
        self.base=Strong() if base is None else base
        self.defect=VorticityDefect()

    def begin(self,x,horizon,exclude=None):
        self.base.begin(x,horizon,exclude)
        self.prepare(x)

    def prepare(self,x):
        self.defect.begin(x,"vortex")
        self.speed=x.square().sum(1).mean((1,2,3)).sqrt().clamp_min(.001)
        self.amplitude=wave(x).square().mean((2,3,4),keepdim=True).sqrt().clamp_min(.001)
        self.previous=None

    def conditioning(self,t):
        age=self.speed.new_full(self.speed.shape,t/(80+t))
        speed=(self.speed/.2).log().clamp(-2,2)
        return torch.stack((torch.ones_like(speed),age,speed,age*speed),-1)

    def step(self,t,w,seeds=None,intervention="full"):
        old=self.base.strong
        h=old.h
        b,_=self.base.native.draw(h,seeds)
        p=old.step(t,b,self.base.gains)[0]
        return self.release(t,h,b,p,w,intervention)

    def release(self,t,h,b,p,w,intervention):
        old=self.base.strong
        a,g,d=wave(p),wave(b-p),wave(self.defect.fields(h,p,"vortex")[1])
        if not t:
            self.previous=(a,g,d)
            self.first=self.previous
            return p,p,None,None
        if self.mode=="initial_only":
            u,g,d=self.first
            prev=(u,g,d)
        else:
            u=a
            prev=(a,g,d) if self.mode=="reset" else self.previous
        # Drive the persisted signed estimate into the next window and admit
        # new evidence from the actual current draw and the vorticity defect.
        state,old_gap,old_defect=prev
        f=torch.stack((u,g,d,state,
                       directional(apply(self.inside,g),u),directional(apply(self.inside,d),u),
                       directional(apply(self.across,state),u),
                       directional(apply(self.across,.5*(old_gap+old_defect)),u)),-1)
        q=self.conditioning(t)
        change=torch.zeros_like(p)
        if w is not None:
            coeff=torch.einsum("bq,cqk->bck",q,w)
            change=wave(torch.einsum("bctyxk,bck->bctyx",f,coeff))
            rms=change.square().mean((2,3,4),keepdim=True).clamp_min(1e-16).sqrt()
            change=change*(self.amplitude/rms).clamp(max=1)
        if intervention in ("plus","minus","energy","plus_early","plus_clear"):
            v=directional(change,a)
            if intervention=="energy":
                axes=(2,3,4)
                change=a*((1+v.square().sum(axes,keepdim=True)/a.square().sum(axes,keepdim=True).clamp_min(1e-15)).sqrt()-1)
            else:change=-v if intervention=="minus" else v
        if intervention=="off" or (intervention in ("early","plus_early") and t>=40):change=torch.zeros_like(change)
        if intervention in ("clear","plus_clear"):
            self.previous=(torch.zeros_like(change),g,d)
        else:
            self.previous=(change,g,d)
        old.h=(p+change).contiguous()
        return old.h,p,f,q


class Moments:
    def __init__(self,fields=N_FIELDS):
        self.fields=fields
        n=4*fields
        self.xx=torch.zeros(2,n,n,device="cuda",dtype=torch.float64)
        self.xy=torch.zeros(2,n,device="cuda",dtype=torch.float64)

    def add(self,f,q,y,mass):
        mat=f.flatten(2,-2)
        gram=mat.transpose(-1,-2)@mat
        rhs=(mat.transpose(-1,-2)@y.flatten(2).unsqueeze(-1)).squeeze(-1)
        self.xx+=torch.einsum("bcij,bp,bq,b->cpiqj",gram,q,q,mass).reshape_as(self.xx)
        self.xy+=torch.einsum("bci,bp,b->cpi",rhs,q,mass).reshape_as(self.xy)

    def solve(self):
        diag=self.xx.diagonal(dim1=-2,dim2=-1)
        shrink=.12*diag+.002*diag.mean(-1,keepdim=True)+1e-10
        return torch.linalg.solve(self.xx+torch.diag_embed(shrink),self.xy.unsqueeze(-1)).reshape(2,4,self.fields).float()


@torch.inference_mode()
def fit(mode,seed,epochs,horizon):
    ds=Episodes("dipred","fit")
    rows=ds.cases(horizon,"fit",seed)
    by_re=pd.Series([r["re"] for r in rows]).value_counts().to_dict()
    model=Transport(mode)
    w=None
    start=time.perf_counter()
    for e in range(epochs):
        stats=Moments()
        for batch in groups(rows,6):
            s=ds.load(batch,horizon)
            x=s[:,:,:20].contiguous()
            model.begin(x,horizon,[r["group"] for r in batch])
            mass=x.square().mean((1,2,3,4)).clamp_min(1e-6).rsqrt()/x.new_tensor([by_re[r["re"]] for r in batch])
            for t in range(0,horizon,20):
                v,p,f,q=model.step(t,w)
                if t:stats.add(f,q,wave(s[:,:,20+t:40+t]-p),mass)
        w=stats.solve()
        print("fit",mode,seed,e+1,round(time.perf_counter()-start,1),flush=True)
    torch.save(dict(mode=mode,seed=seed,epochs=epochs,horizon=horizon,w=w.cpu(),kernels=[w.cpu() for w in (model.inside,model.across)],
                    seconds=time.perf_counter()-start,source_files=sorted({r["file"] for r in rows}),
                    teacher_draws_per_source_condition=0 if mode in ("empirical","smooth") else 8,
                    teacher_noise_stream=(None if mode in ("empirical","smooth") else 1907 if mode=="other_draws" else 872)),asset(mode,seed))


@torch.inference_mode()
def score(mode,seed,horizon,noise,actions):
    ck=torch.load(asset(mode,seed),map_location="cuda")
    w=ck["w"]
    model=Transport(mode,ck["kernels"])
    data=Episodes("dipred","dev")
    cases=data.cases(horizon,"dev")
    for action in actions:
        out=[]
        for batch in groups(cases,4):
            s=data.load(batch,horizon)
            x=s[:,:,:20].contiguous()
            model.begin(x,horizon)
            for t in range(0,horizon,20):
                v,p,_,_=model.step(t,w,seeds_for(batch,noise,t),action)
                y=s[:,:,20+t:40+t]
                if not torch.isfinite(v).all():raise ValueError((mode,t))
                record(out,"single_diffusion",seed,"dev",mode,batch,t,v,y)
                for i,row in enumerate(out[-len(batch):]):
                    delta=v[i]-p[i]
                    row.update(increment_energy=float(delta.square().mean()),signed_work=float((delta*(y[i]-p[i])).mean()))
        df=pd.DataFrame(out)
        tag="zero" if noise is None else f"noise{noise}"
        df.to_csv(ROOT/"results/matched"/f"probability_transport_dev_{horizon}_{mode}_s{seed}_{tag}_{action}.csv.gz",index=False)
        stats=[df[(df.t>=a)&(df.t<b)].groupby(["condition","file"]).mse.mean().groupby("condition").mean().mean() for a,b in [(0,200),(20,200),(160,200),(0,horizon)]]
        print("development",mode,seed,horizon,tag,action,stats,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("fit","score"))
    p.add_argument("--modes",choices=MODES,nargs="+",default=["paired"])
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--horizon",type=int,default=400)
    p.add_argument("--noise-seed",type=int)
    p.add_argument("--actions",choices=("full","plus","minus","energy","early","clear","plus_early","plus_clear"),nargs="+",default=["full"])
    args=p.parse_args()
    configure("cuda")
    for mode in args.modes:
        if args.task=="fit":fit(mode,args.seed,args.epochs,args.horizon)
        else:score(mode,args.seed,args.horizon,args.noise_seed,args.actions)
