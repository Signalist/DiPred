"""Learn the full physical-time waveform of an antithetic conditional-mean offset."""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from .data import CACHE, Episodes, ROOT, groups
from .even_moment_student import wave
from .even_response_probe import issued
from .inflow_observability import Observer
from .parent_offset_transfer import Captured, shape
from .refinement_response import seeds_for
from .single_diffusion import sample_seed
from wake_audit.evaluate import configure

MODES=("ordered","unordered","fields")


def asset(mode,seed):
    return ROOT/"weights"/f"signed_offset_{mode}_s{seed}.pt"


def history_features(model,x,h,t,row_seeds):
    runner=model.gain.path.native
    net=runner.native.net.net
    states=[]
    def capture(module,args,out):
        states.append(out)
    hook=net.register_forward_hook(capture)
    try:
        p,f=model.gain.predict(t,row_seeds,"full")
        p=model.gain.release(t,p,f,"speed_lead",model.w,"full")
    finally:
        hook.remove()
    if len(states)!=4*(len(x) if row_seeds is not None else 1):
        raise RuntimeError("unexpected native schedule")
    clean=[torch.cat(states[i::4]) for i in range(4)] if row_seeds is not None else states
    b=runner.field
    sd=runner.native.std
    early=(clean[0]-clean[3])*sd
    middle=(clean[2]-clean[3])*sd
    rate=torch.full_like(x[:,:1],t/(80+t))
    coords_y=torch.linspace(-1,1,32,device=x.device)[None,None,None,:,None].expand_as(rate)
    coords_x=torch.linspace(-1,1,64,device=x.device)[None,None,None,None,:].expand_as(rate)
    feats=torch.cat((wave(x),wave(h),wave(p),b-p,x.mean(2,keepdim=True).expand_as(x),
                     p.mean(2,keepdim=True).expand_as(p),early,middle,rate,coords_y,coords_x),1)
    return p,feats


@torch.inference_mode()
def collect(seed):
    ds=Episodes("dipred","fit")
    rows=ds.cases(200,"fit",seed)
    rows=[r for file in sorted({r["file"] for r in rows}) for r in [v for v in rows if v["file"]==file][::2]]
    m=Observer()
    m.gain.path.native=Captured(m.gain.path.native.native)
    out=[]
    for batch in groups(rows,4):
        s=ds.load(batch,200)
        x=s[:,:,:20].contiguous()
        m.gain.begin(x,200,"ordered",[r["group"] for r in batch])
        for t in range(0,200,20):
            h=m.gain.path.strong.h
            if t not in (20,80,140):
                issued(m,h,t,batch)
                continue
            m.gain.path.native.sign=0
            p,features=history_features(m,x,h,t,None)
            pairs=[]
            for j in range(2):
                noise=1094127+seed+j*713
                a,b=[issued(m,h,t,batch,noise,sgn) for sgn in (1,-1)]
                pairs.append((a+b)*.5-p)
            mean=(pairs[0]+pairs[1])*.5
            target=torch.cat((shape(mean,p),mean.mean(2,keepdim=True).expand_as(p)),1)
            m.gain.path.strong.h=p
            for i,r in enumerate(batch):
                # Preserve small physical targets at fp32. Inputs are bounded
                # velocities, stored at fp16 only in this disposable cache.
                out.append((r,t,features[i].half().cpu(),target[i].cpu(),p[i].cpu()))
    return out


class OffsetNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.lead=nn.Parameter(torch.randn(1,4,20,1,1)*.1)
        self.enter=nn.Conv3d(23,20,1)
        self.spatial=nn.Conv3d(20,20,(1,3,3),padding=(0,1,1))
        self.temporal=nn.Conv3d(20,20,(5,1,1),padding=(2,0,0))
        self.dilated=nn.Conv3d(20,20,(1,3,3),padding=(0,2,2),dilation=(1,2,2))
        self.exit=nn.Conv3d(20,4,1)
        nn.init.zeros_(self.exit.weight)
        nn.init.zeros_(self.exit.bias)

    def forward(self,x,mode,permutation=None):
        if mode=="fields":
            x=torch.cat((x[:,:12],torch.zeros_like(x[:,12:16]),x[:,16:]),1)
        z=torch.cat((x,self.lead.expand(len(x),-1,-1,x.size(3),x.size(4))),1)
        def reorder(a,perm):
            return a.gather(2,perm[:,None,:,None,None].expand(-1,a.size(1),-1,a.size(3),a.size(4)))
        if mode=="unordered":
            z=reorder(z,permutation)
        h=F.silu(self.enter(z))
        h=h+F.silu(self.spatial(h))
        h=h+F.silu(self.temporal(h))
        res=self.exit(h+F.silu(self.dilated(h)))
        if mode=="unordered":
            res=reorder(res,permutation.argsort(1))
        return torch.cat((wave(res[:,:2]),res[:,2:].mean(2,keepdim=True).expand_as(res[:,2:])),1)


def permutations(rows,t,device):
    keys=[sample_seed(7813,r["file"],r["start"],lead) for r,lead in zip(rows,t)]
    return torch.stack([torch.randperm(20,generator=torch.Generator().manual_seed(k)) for k in keys]).to(device)


class Predictor:
    def __init__(self,mode,seed):
        self.mode=mode
        d=torch.load(asset(mode,seed),map_location="cuda")
        self.net=OffsetNet().cuda().eval()
        self.net.load_state_dict(d["net"])
        self.mx,self.sx,self.sy=d["mean"],d["scale"],d["target_scale"]

    def __call__(self,features,p,rows,t):
        perm=permutations(rows,[t]*len(rows),p.device) if self.mode=="unordered" else None
        out=self.net(((features-self.mx)/self.sx).clamp(-7,7),self.mode,perm)*self.sy
        return shape(out[:,:2],p),out[:,2:]


def train(mode,seed,data,steps):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=OffsetNet().cuda()
    held=set(sorted({r["re"] for r,t,x,y,p in data})[1::3])
    train=[r for r in data if r[0]["re"] not in held]
    validation=[r for r in data if r[0]["re"] in held]
    xx=torch.stack([d[2] for d in train]).cuda().float()
    yy=torch.stack([d[3] for d in train]).cuda()
    mx=xx.mean((0,2,3,4),keepdim=True)
    sx=xx.std((0,2,3,4),keepdim=True).clamp_min(1.e-7)
    sy=yy.square().mean((0,2,3,4),keepdim=True).sqrt().clamp_min(1.e-8)
    xx=((xx-mx)/sx).clamp(-7,7)
    yy=yy/sy
    counts=pd.Series([d[0]["re"] for d in train]).value_counts()
    mass=np.array([1./counts[d[0]["re"]] for d in train])
    perm=permutations([d[0] for d in train],[d[1] for d in train],xx.device)
    optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,steps,eta_min=.0002)
    start=time.perf_counter()
    for k in range(steps):
        idx=rng.choice(len(train),8,p=mass/mass.sum())
        iy=int(rng.integers(0,17))
        ix=int(rng.integers(0,49))
        z=xx[idx,:,:,iy:iy+16,ix:ix+16]
        target=yy[idx,:,:,iy:iy+16,ix:ix+16]
        v=net(z,mode,perm[idx])
        # Supervise only the patch interior, with the physical margin kept as
        # context so crop edges do not become spurious motion boundaries.
        loss=(v-target)[:,:,:,3:-3,3:-3].square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        optim.step()
        schedule.step()
    torch.save(dict(net=net.state_dict(),mean=mx,scale=sx,target_scale=sy,steps=steps,seed=seed,
                    fit_files=sorted({a[0]["file"] for a in train}),held=sorted(held),
                    seconds=time.perf_counter()-start),asset(mode,seed))
    out=[]
    pred=Predictor(mode,seed)
    with torch.inference_mode():
        for batch in groups(validation,4):
            # Stored windows can have distinct leads. Each permutation is keyed
            # by its actual released window, as during deployment.
            for r,t,z,target,p in batch:
                a,b=pred(z[None].cuda().float(),p[None].cuda(),[r],t)
                gt=target[None].cuda()
                for name,v,y in (("direction",a,gt[:,:2]),("mean",b,gt[:,2:])):
                    low=lambda u:u.reshape(1,2,4,5,32,64).mean(3,keepdim=True).expand(-1,-1,-1,5,-1,-1).reshape_as(u)
                    for freq,pv,py in (("all",v,y),("within_five",v-low(v),y-low(y))):
                        if name=="mean" and freq=="within_five":
                            continue
                        out.append(dict(file=r["file"],condition=r["re"],origin=r["start"],t=t,component=name,band=freq,
                                        mse=float((pv-py).square().mean()),power=float(py.square().mean()),
                                        align=float((pv*py).mean()),energy=float(pv.square().mean())))
    df=pd.DataFrame(out)
    df.to_csv(ROOT/"results"/f"signed_offset_fit_{mode}_s{seed}.csv.gz",index=False)
    stat=df.groupby(["component","band","condition","file"])[["mse","power"]].mean().groupby(["component","band","condition"]).mean().groupby(["component","band"]).mean()
    print("waveform student",seed,mode,(1-stat.mse/stat.power).to_dict(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    ap.add_argument("--steps",type=int,default=420)
    a=ap.parse_args()
    configure("cuda")
    data=collect(a.seed)
    for mode in a.modes:
        train(mode,a.seed,data,a.steps)
