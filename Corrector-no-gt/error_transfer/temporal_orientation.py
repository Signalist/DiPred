"""Orient each site's twenty-frame velocity waveform at exactly fixed mean and energy."""
import argparse
import math
import time

import pandas as pd
import torch
from scipy.optimize import minimize_scalar

from .data import Episodes, ROOT, groups
from .inflow_observability import Observer
from .metrics import record
from .refinement_response import seeds_for
from .single_diffusion import sample_seed
from wake_audit.evaluate import configure


ARMS=("rigid","local","current","carry","velocity","initial","unordered")
MEMORY=("carry","velocity","initial","unordered")


def asset(seed):
    return ROOT/"weights"/f"temporal_orientation_s{seed}.pt"


def centered(v):
    return v-v.mean(dim=-1,keepdim=True)


def temporal(v):
    return centered(v.permute(0,1,3,4,2))


def shuffled(v,rows,t):
    perm=[torch.randperm(20,generator=torch.Generator().manual_seed(
        sample_seed(63271,r["file"],r["start"],t))) for r in rows]
    ix=torch.stack(perm).to(v.device).reshape(len(rows),1,1,1,20)
    return v.gather(-1,ix.expand_as(v))


def features(name,p,now,previous,h,first,permuted):
    if name in ("rigid","local"):
        return p
    pieces=[p,now]
    if name in MEMORY:
        pieces.append({"carry":previous,"velocity":h,"initial":first,"unordered":permuted}[name])
    return torch.cat(pieces,-1)


def tangent(v,p):
    energy=p.square().sum(-1,keepdim=True)
    return centered(v-p*((v*p).sum(-1,keepdim=True)/energy.clamp_min(1.e-30)))


def orient(p,d,theta):
    norm=p.square().sum(-1,keepdim=True).sqrt()
    if theta==0.:
        return p
    # Parameterizing the mixing angle by sin/cos avoids large gains for a
    # weak readout. At zero tangent the original waveform is returned.
    moved=math.cos(theta)*p+math.sin(theta)*d
    length=moved.square().sum(-1,keepdim=True).sqrt()
    return torch.where((length>1.e-15)&(norm>1.e-15),moved*(norm/length.clamp_min(1.e-30)),p)


class Path:
    def __init__(self):
        self.base=Observer()

    def begin(self,x,h,exc=None):
        self.base.gain.begin(x,h,"ordered",exc)
        self.prior=self.first=None

    def issue(self,t,rows,noise=None):
        m=self.base
        h=m.gain.path.strong.h
        p,f=m.gain.predict(t,seeds_for(rows,noise,t),"full")
        p=m.gain.release(t,p,f,"speed_lead",m.w,"full")
        current=temporal(p-m.gain.path.native.field)
        prior=self.prior
        self.prior=current
        if t==0:
            self.first=current
            return p,None
        return p,(temporal(p),current,prior,temporal(h),self.first)

    def update(self,t,rows,noise,name,rule):
        p,parts=self.issue(t,rows,noise)
        if not t or name=="base":
            return p,p
        p0,now,previous,h,first=parts
        key="carry" if name=="opposite" else name
        z=features(key,p0,now,previous,h,first,shuffled(previous,rows,t) if key=="unordered" else None)
        d=tangent(torch.einsum("bcyxi,cij->bcyxj",z,rule["coef"]),p0)
        if name=="opposite":
            d=-d
        ac=orient(p0,d,rule["theta"])
        v=(p+(ac-p0).permute(0,1,4,2,3)).contiguous()
        self.base.gain.path.strong.h=v
        return v,p


@torch.inference_mode()
def collect(seed):
    ds=Episodes("dipred","fit")
    cases=ds.cases(200,"fit",seed)
    held=set(sorted({r["re"] for r in cases})[1::3])
    m=Path()
    rows=[]
    for batch in groups(cases,5):
        s=ds.load(batch,200)
        m.begin(s[:,:,:20].contiguous(),200,[r["group"] for r in batch])
        for t in range(0,200,20):
            p,parts=m.issue(t,batch)
            if not t:
                continue
            p0,now,prev,h,first=parts
            e=temporal(s[:,:,20+t:40+t]-p)
            vals=(p0,now,prev,h,first,shuffled(prev,batch,t),e)
            for i,r in enumerate(batch):
                g=torch.Generator().manual_seed(sample_seed(seed,r["file"],r["start"],t))
                ix=torch.randperm(2048,generator=g)[:128].cuda()
                rows.append((r,t,[v[i].reshape(2,2048,20).index_select(1,ix).cpu() for v in vals]))
    return rows,held


def arrays(rows):
    a=[torch.cat([v[i] for r,t,v in rows],dim=1).cuda().double() for i in range(7)]
    counts=pd.Series([r["re"] for r,t,v in rows]).value_counts()
    w=torch.tensor([1./counts[r["re"]] for r,t,v in rows],device="cuda",dtype=torch.float64).repeat_interleave(128)
    return a,w/w.sum()


def solve(name,a,w):
    p,now,prev,h,first,perm,e=a
    target=tangent(e,p)
    z=features(name,p,now,prev,h,first,perm)
    cov=(z.transpose(1,2)*w)@z
    if name=="rigid":
        # Procrustes with equal weight on the measured field and preservation
        # of the original waveform. Remove the temporal DC before fitting.
        m=(z.transpose(1,2)*w)@(p+e)+cov
        u,_,vh=torch.linalg.svd(m)
        fix=torch.ones(2,20,device=p.device,dtype=p.dtype)
        fix[:,-1]=torch.linalg.det(u@vh).sign()
        q=(u*fix[:,None,:])@vh
        return q-torch.eye(20,device=p.device,dtype=p.dtype)
    norm=cov.diagonal(dim1=-2,dim2=-1).clamp_min(1.e-18).sqrt()
    zcov=cov/norm[:,:,None]/norm[:,None,:]
    xy=(z.transpose(1,2)*w)@target
    ridge=.12*torch.eye(z.size(-1),device=p.device,dtype=p.dtype)
    return torch.linalg.solve(zcov+ridge,xy/norm[:,:,None])/norm[:,:,None]


def calibration(name,a,w,coef):
    p,now,prev,h,first,perm,e=a
    z=features(name,p,now,prev,h,first,perm)
    d=tangent(z@coef,p)
    den=p.square().sum(-1)
    size=d.square().sum(-1)/den.clamp_min(1.e-30)
    y=p+e
    dot_p=(y*p).sum(-1)
    dot_d=(y*d).sum(-1)
    def change(theta):
        c,s=math.cos(theta),math.sin(theta)
        norm=(c*c+s*s*size).sqrt().clamp_min(1.e-20)
        value=(c*dot_p+s*dot_d)/norm-dot_p
        return float((value*w).sum()/20)
    # Fit only to the three source calibration regimes, minimizing the exact
    # directional squared error reduction in the fixed-energy family.
    upper=math.pi/2-1.e-5
    sol=minimize_scalar(lambda t:-change(t),bounds=(0.,upper),method="bounded",options={"xatol":1.e-6})
    theta=max((0.,float(sol.x),upper),key=change)
    return theta,change(theta)


@torch.inference_mode()
def fit(seed):
    tic=time.perf_counter()
    rows,held=collect(seed)
    fitrows=[r for r in rows if r[0]["re"] not in held]
    calrows=[r for r in rows if r[0]["re"] in held]
    data,w=arrays(fitrows)
    cal,wc=arrays(calrows)
    rules={}
    for name in ARMS:
        coef=solve(name,data,w)
        theta,delta=calibration(name,cal,wc,coef)
        rules[name]=dict(coef=coef.float().cpu(),theta=theta,source_delta=delta)
    torch.save(dict(rules=rules,seed=seed,fit_files=sorted({r[0]["file"] for r in fitrows}),
                    cal_files=sorted({r[0]["file"] for r in calrows}),seconds=time.perf_counter()-tic),asset(seed))
    print("orientation",seed,{a:round(v["theta"],4) for a,v in rules.items()},flush=True)


@torch.inference_mode()
def score(seed,arms,horizon,noise):
    ds=Episodes("dipred","dev")
    rules=torch.load(asset(seed),map_location="cuda")["rules"]
    m=Path()
    for name in arms:
        out=[]
        for rows in groups(ds.cases(horizon,"dev"),4):
            s=ds.load(rows,horizon)
            m.begin(s[:,:,:20].contiguous(),horizon)
            for t in range(0,horizon,20):
                v,p=m.update(t,rows,noise,name,rules.get("carry" if name=="opposite" else name))
                if not v.isfinite().all():
                    raise RuntimeError((name,seed,t))
                y=s[:,:,20+t:40+t]
                record(out,"single_diffusion",seed,"dev",name,rows,t,v,y)
                d=v-p
                power=temporal(p).square().mean(-1)
                change=temporal(v).square().mean(-1)-power
                axes=(1,2,3,4)
                extra=torch.stack(((2*d*(y-p)-d.square()).mean(axes),d.square().mean(axes),
                                  d.mean(2).abs().amax((1,2,3)),change.abs().amax((1,2,3))),1).cpu().tolist()
                for row,a in zip(out[-len(rows):],extra):
                    row.update(zip(("direct","energy","max_mean_change","max_power_change"),a))
        df=pd.DataFrame(out)
        tag="zero" if noise is None else str(noise)
        df.to_csv(ROOT/"results/matched"/f"temporal_orientation_dev_{horizon}_s{seed}_{tag}_{name}.csv.gz",index=False)
        a=df[(df.t>=20)&(df.t<200)].groupby(["condition","file"])[["mse","direct"]].mean().groupby("condition").mean().mean()
        print("orientation rollout",seed,name,horizon,tag,a.to_dict(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("task",choices=("fit","score"))
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--horizon",type=int,default=400)
    ap.add_argument("--noise-seed",type=int)
    ap.add_argument("--arms",nargs="+",choices=("base",*ARMS,"opposite"),default=["base",*ARMS,"opposite"])
    args=ap.parse_args()
    configure("cuda")
    if args.task=="fit":
        fit(args.seed)
    else:
        score(args.seed,args.arms,args.horizon,args.noise_seed)
