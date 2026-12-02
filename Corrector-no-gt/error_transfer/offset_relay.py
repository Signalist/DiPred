"""Pass a signed parent error estimate to a new baseline via a distilled directional derivative."""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT, groups
from .even_response_probe import issued
from .inflow_observability import Observer
from .metrics import record
from .parent_offset_transfer import Captured, shape
from .refinement_response import seeds_for
from .signed_offset_observer import Predictor, history_features
from .single_diffusion import sample_seed
from wake_audit.evaluate import configure

KERNELS=("ordered","diagonal","unordered")
ARMS=("base","relay","diagonal","unordered","fixed_B","current","first","fields","unordered_sender","sent")


def kernel_asset(seed):
    return ROOT/"weights"/f"offset_relay_kernel_s{seed}.pt"


def gain_asset(seed):
    return ROOT/"weights"/f"offset_relay_gain_s{seed}.pt"


def reorder(z,batch,t):
    items=[]
    for v,r in zip(z,batch):
        gen=torch.Generator().manual_seed(sample_seed(55321,r["file"],r["start"],t))
        idx=torch.randperm(20,generator=gen).to(z.device)
        items.append(v.index_select(1,idx))
    return torch.stack(items)


def scales(d):
    flat=d.flatten(1,2)
    return torch.cat((flat,F.avg_pool2d(flat,5,1,2,count_include_pad=False),
                      F.avg_pool2d(flat,11,1,5,count_include_pad=False)),1)


def ridge(xx,xy):
    sd=xx.diag().clamp_min(1.e-22).sqrt()
    gram=xx/sd[:,None]/sd
    w=torch.linalg.solve(gram+.08*torch.eye(len(xx),dtype=xx.dtype,device=xx.device),xy/sd[:,None])
    return w/sd[:,None]


@torch.inference_mode()
def fit_kernel(seed):
    ds=Episodes("dipred","fit")
    cases=ds.cases(200,"fit",seed)
    rows=[r for f in sorted({r["file"] for r in cases}) for r in [v for v in cases if v["file"]==f][::2]]
    reserved=set(sorted({r["re"] for r in rows})[1::3])
    counts=pd.Series([r["re"] for r in rows]).value_counts()
    m=Observer()
    m.gain.path.native=Captured(m.gain.path.native.native)
    xx={}
    for held in (False,True):
        for kind in ("ordered","unordered"):
            xx[held,kind]=torch.zeros(1120,1120,device="cuda",dtype=torch.float64)
    split=[]
    for batch in groups(rows,4):
        seq=ds.load(batch,200)
        m.gain.begin(seq[:,:,:20].contiguous(),200,"ordered",[r["group"] for r in batch])
        for t in range(0,200,20):
            h=m.gain.path.strong.h
            p=issued(m,h,t,batch)
            if t not in (20,80,140):
                continue
            child=issued(m,p,t+20,batch)
            b0=m.gain.path.native.field
            for j in range(2):
                a,b=[issued(m,h,t,batch,40831+seed+399*j,sgn) for sgn in (1,-1)]
                d=shape((a+b)*.5-p,p)
                # Use an additional independent temporal-order intervention on
                # the source, so the Jacobian must act on the supplied vector.
                if j:
                    d=reorder(d,batch,t)
                c=issued(m,(p+d).contiguous(),t+20,batch)
                b1=m.gain.path.native.field
                cached=correct_cached(m,(p+d).contiguous(),b0,t+20)
                target=(b1-b0).flatten(1,2).flatten(2).transpose(1,2)
                truth=seq[:,:,40+t:60+t]-child
                for kind,change in (("ordered",c-child),("cached",cached-child),("via_B",c-cached)):
                    q=shape(change,child)
                    a=torch.stack(((q*truth).mean((1,2,3,4)),q.square().mean((1,2,3,4)),
                                   truth.square().mean((1,2,3,4))),1).cpu().tolist()
                    for r,values in zip(batch,a):
                        split.append(dict(file=r["file"],condition=r["re"],origin=r["start"],t=t,
                                          shuffled=j,branch=kind,align=values[0],energy=values[1],mse=values[2]))
                for key in ("ordered","unordered"):
                    v=d if key=="ordered" else reorder(d,batch,t)
                    z=F.unfold(scales(v),3,padding=1).transpose(1,2)
                    for i,r in enumerate(batch):
                        offset=sample_seed(seed,r["file"],r["start"],t)%8
                        w=torch.cat((z[i,offset::8],target[i,offset::8]),1).double()
                        xx[r["re"] in reserved,key].addmm_(w.T,w,alpha=1/float(counts[r["re"]]))
            m.gain.path.strong.h=p
    kernels={}
    stats=[]
    for name in KERNELS:
        key="unordered" if name=="unordered" else "ordered"
        g=xx[False,key]
        if name=="diagonal":
            w=torch.zeros(1080,40,device=g.device,dtype=g.dtype)
            for lead in range(20):
                ci=lead+torch.arange(6,device=g.device)*20
                ix=(ci[:,None]*9+torch.arange(9,device=g.device)).flatten()
                iy=torch.tensor([lead,20+lead],device=g.device)
                w[ix[:,None],iy]=ridge(g[ix[:,None],ix],g[ix[:,None],1080+iy])
        else:
            w=ridge(g[:1080,:1080],g[:1080,1080:])
        kernels[name]=w.T.reshape(40,120,3,3).contiguous().float().cpu()
        for held in (False,True):
            v=xx[held,key]
            power=(w*(v[:1080,:1080]@w)).sum()
            align=(w*v[:1080,1080:]).sum()
            yy=v[1080:,1080:].trace()
            stats.append(dict(mode=name,held=held,explained=float((2*align-power)/yy)))
    torch.save(dict(kernels=kernels,reserved=sorted(reserved),seed=seed),kernel_asset(seed))
    pd.DataFrame(stats).to_csv(ROOT/"results"/f"offset_relay_kernel_s{seed}.csv",index=False)
    pd.DataFrame(split).to_csv(ROOT/"results"/f"offset_relay_branches_s{seed}.csv.gz",index=False)
    print("distilled derivative",seed,stats,flush=True)


class CachedField:
    def __init__(self,b):
        self.b=b

    def draw(self,h,seeds=None,capture=False):
        return self.b,[]


def correct_cached(m,h,b,t):
    # Only re-evaluate the frozen algebra of the Corrector. Its call to draw
    # is served by the already issued field, with zero native network calls.
    path=m.gain.path
    sampler,history=path.native,path.strong.h
    try:
        path.native=CachedField(b)
        path.strong.h=h
        p,f=m.gain.predict(t,None,"full")
        return m.gain.release(t,p,f,"speed_lead",m.w,"full")
    finally:
        path.native,path.strong.h=sampler,history


class Relay:
    def __init__(self,seed,arm,k=None):
        self.model=Observer()
        self.arm=arm
        mode={"fields":"fields","unordered_sender":"unordered"}.get(arm,"ordered")
        self.pred=Predictor(mode,seed)
        self.k=k or torch.load(kernel_asset(seed),map_location="cuda")["kernels"]
        self.sender=mode

    def begin(self,x,horizon,excluded=None):
        self.x=x
        self.model.gain.begin(x,horizon,"ordered",excluded)
        self.memory=None

    def output(self,h,b,p,state,t,batch,kind):
        q=state
        if kind=="unordered":
            q=reorder(q,batch,t-20)
        if kind!="fixed_B":
            which=kind if kind in ("unordered","diagonal") else "ordered"
            db=F.conv2d(scales(q),self.k[which],padding=1).reshape_as(b)
        else:
            db=0
        shifted=correct_cached(self.model,(h+state).contiguous(),b+db,t)
        return shape(shifted-p,p)

    def step(self,t,batch,noise,gain):
        m=self.model
        h=m.gain.path.strong.h
        p,features=history_features(m,self.x,h,t,seeds_for(batch,noise,t))
        if self.arm=="base":
            return p,p,torch.zeros_like(p)
        current,_=self.pred(features,p,batch,t)
        previous=self.memory
        if t==20 or (self.arm!="first" and t>20):
            self.memory=current
        if t<40:
            return p,p,torch.zeros_like(p)
        if self.arm=="sent":
            q=current
        else:
            state=current if self.arm=="current" else previous
            q=self.output(h,m.gain.path.native.field,p,state,t,batch,self.arm)
        v=(p+gain*q).contiguous()
        m.gain.path.strong.h=v
        return v,p,q


@torch.inference_mode()
def calibrate(seed):
    ds=Episodes("dipred","fit")
    ck=torch.load(kernel_asset(seed),map_location="cuda")
    rows=[r for r in ds.cases(200,"fit",seed) if r["re"] in ck["reserved"]]
    counts=pd.Series([r["re"] for r in rows]).value_counts()
    # All arms are fitted on the same unchanged histories. Their only
    # deployment calibration is one nonnegative physical-MSE gain.
    model=Relay(seed,"relay",ck["kernels"])
    observers={name:Predictor(name,seed) for name in ("fields","unordered")}
    stats={a:torch.zeros(2,dtype=torch.float64,device="cuda") for a in ARMS if a!="base"}
    for batch in groups(rows,4):
        s=ds.load(batch,200)
        x=s[:,:,:20].contiguous()
        model.begin(x,200,[r["group"] for r in batch])
        first=last=None
        mass=x.new_tensor([1/counts[r["re"]] for r in batch])
        for t in range(0,200,20):
            h=model.model.gain.path.strong.h
            p,z=history_features(model.model,x,h,t,None)
            if t==0:
                continue
            b=model.model.gain.path.native.field
            cur={"relay":model.pred(z,p,batch,t)[0]}
            cur.update({a:obs(z,p,batch,t)[0] for a,obs in observers.items()})
            if t==20:
                first=last=cur
                continue
            for arm in stats:
                if arm=="sent":
                    q=cur["relay"]
                else:
                    carrier={"first":first["relay"],"current":cur["relay"],"unordered_sender":last["unordered"],
                             "fields":last["fields"]}.get(arm,last["relay"])
                    q=model.output(h,b,p,carrier,t,batch,arm)
                e=s[:,:,20+t:40+t]-p
                terms=torch.stack(((q*e).mean((1,2,3,4)),q.square().mean((1,2,3,4))),1)
                stats[arm]+=(terms*mass[:,None]).sum(0)
            last=cur
    gains={a:float((v[0]/v[1].clamp_min(1.e-18)).clamp(0,1.5)) for a,v in stats.items()}
    torch.save(dict(gains=gains,source_files=sorted({r["file"] for r in rows})),gain_asset(seed))
    print("source gains",seed,gains,flush=True)


@torch.inference_mode()
def evaluate(seed,arms,horizon,noise):
    ds=Episodes("dipred","dev")
    gains=torch.load(gain_asset(seed),map_location="cpu")["gains"]
    for arm in arms:
        model=Relay(seed,arm)
        out=[]
        for batch in groups(ds.cases(horizon,"dev"),4):
            s=ds.load(batch,horizon)
            model.begin(s[:,:,:20].contiguous(),horizon)
            for t in range(0,horizon,20):
                v,p,q=model.step(t,batch,noise,gains.get(arm,0))
                if not v.isfinite().all():
                    raise RuntimeError((arm,seed,t))
                y=s[:,:,20+t:40+t]
                record(out,"single_diffusion",seed,"dev",arm,batch,t,v,y)
                d=v-p
                z=torch.stack(((2*d*(y-p)-d.square()).mean((1,2,3,4)),d.square().mean((1,2,3,4)),
                               d.mean(2).abs().amax((1,2,3))),1).cpu().tolist()
                for row,w in zip(out[-len(batch):],z):
                    row.update(zip(("direct","energy","max_time_mean"),w))
        df=pd.DataFrame(out)
        tag="zero" if noise is None else str(noise)
        df.to_csv(ROOT/"results/matched"/f"offset_relay_dev_{horizon}_s{seed}_{tag}_{arm}.csv.gz",index=False)
        a=df[(df.t>=20)&(df.t<200)].groupby(["condition","file"])[["mse","direct"]].mean().groupby("condition").mean().mean()
        print("own rollout",seed,arm,horizon,tag,a.to_dict(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("task",choices=("kernel","gain","score"))
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--horizon",type=int,default=400)
    ap.add_argument("--noise-seed",type=int)
    ap.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    args=ap.parse_args()
    configure("cuda")
    if args.task=="kernel":
        fit_kernel(args.seed)
    elif args.task=="gain":
        calibrate(args.seed)
    else:
        evaluate(args.seed,args.arms,args.horizon,args.noise_seed)
