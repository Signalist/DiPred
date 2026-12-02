"""Use signed, time-reversal-odd errors measured on the initial and latest prefixes to estimate residual waves."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT,sha
from .data import ROOT
from .full_residual_train import atomic_save
from .prefix_innovation import TAG,build as short_net,paths as short_paths
from .residual_change import dataset as source_data
from .simple_res_dynamics import SCALE

ARMS=("signed","amplitude","raw","initial_only","current_only")
STEPS=640
BATCH=16


def descriptors(short,h):
    even,odd=short.innovations(h)
    v1,v2,v3,v4=h.unbind(2)
    raw_even=((v4-v3)-(v2-v1))/(2*SCALE)
    raw_odd=(v4-v1)/(2*SCALE)
    return torch.cat((even,odd,raw_even,raw_odd),1)


def features(x,initial,now,age,arm,intervention=None):
    first,last=initial,now
    if arm=="initial_only":last=first
    if arm=="current_only":first=last
    def pack(state,reverse=False):
        a,b=(state[:,4:] if arm=="raw" else state[:,:4]).chunk(2,1)
        if arm=="amplitude":b=b.abs()
        if reverse:b=-b
        return torch.cat((a,b),1)
    fields=[x[:,:2].mean(2),x[:,2:].flatten(1,2),pack(first,intervention=="reverse_initial"),
            pack(last,intervention=="reverse_current"),age]
    return torch.cat(fields,1).contiguous(memory_format=torch.channels_last)


class Wave(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.local=nn.Sequential(nn.Conv2d(35,width,3,padding=1),nn.SiLU())
        self.coarse=nn.Sequential(nn.Conv2d(width,width,5,padding=2),nn.SiLU(),
                                  nn.Conv2d(width,width,3,padding=2,dilation=2),nn.SiLU())
        self.out=nn.Sequential(nn.Conv2d(2*width,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,8,1))
        nn.init.zeros_(self.out[-1].weight);nn.init.zeros_(self.out[-1].bias)

    def forward(self,x):
        z=self.local(x)
        wide=F.interpolate(self.coarse(F.avg_pool2d(z,4)),size=z.shape[-2:],mode="bilinear",align_corners=False)
        u=self.out(torch.cat((z,wide),1)).unflatten(1,(2,4))
        return u-u.mean(2,keepdim=True)


def paths(arm,seed,width):
    stem=f"{TAG}_wave_{arm}_w{width}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),ROOT/"results"/(stem+"_curve.csv")


def short_model(seed):
    model=short_net(seed)
    selected=short_paths(seed)[0]
    model.load_state_dict(torch.load(selected,map_location="cpu")["model"])
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def prepare(seed,role):
    d=source_data(seed,role)
    short=short_model(seed)
    x=d["x"].flatten(0,1)
    prev=x[:,:2]*short.std.unsqueeze(2)+short.mean.unsqueeze(2)
    state=torch.cat([descriptors(short,b) for b in prev.split(32)])
    return dict(x=x,e=d["e"].flatten(0,1),base=d["mse"].flatten(0,1),state=state,cases=d["config"]["episodes"],
                pool=d["config"]["pool"],short_sha=sha(short_paths(seed)[0]))


def batch_features(d,ids,arm,intervention=None):
    ids=torch.as_tensor(ids,device=d["x"].device)
    x=d["x"][ids]
    age=(1./(1+ids%10)).to(x.dtype).view(-1,1,1,1).expand(-1,1,*x.shape[-2:])
    return features(x,d["state"][(ids//10)*10],d["state"][ids],age,arm,intervention)


@torch.inference_mode()
def assess(net,arm,d,intervention=None):
    rows=[]
    for ids in torch.arange(len(d["x"]),device="cuda").split(24):
        v=net(batch_features(d,ids,arm,intervention))
        full=d["e"][ids];tw=full-full.mean(2,keepdim=True)
        m=lambda z:z.mean((1,2,3,4))
        terms=torch.stack((d["base"][ids],m(tw.square()),m(v.square()),m(tw*v),m(2*v*tw-v.square())),1).cpu().tolist()
        for i,record in zip(ids.tolist(),terms):
            file,origin,re=d["cases"][i//10]
            rows.append(dict(file=file,origin=origin,condition=re,t=(i%10)*20,**dict(zip(("base","target","power","dot","gain"),record))))
    return pd.DataFrame(rows)


def summary(rows):
    datasets=[]
    for lo,hi in ((1,20),(21,40),(21,200),(161,200)):
        q=rows[(rows.t>=lo-1)&(rows.t<hi)]
        f=q.groupby(["condition","file"])[["base","target","power","dot","gain"]].mean()
        re=f.groupby(level=0).mean()
        for cond,v in [("equal_Re",re.mean()),*re.iterrows()]:
            files=f if cond=="equal_Re" else f.xs(cond)
            datasets.append(dict(lo=lo,hi=hi,condition=cond,gain_pct=100*v.gain/v.base,
                wave_r2_pct=100*v.gain/v.target,cos=v["dot"]/(v.power*v.target)**.5 if v.power else 0.,
                better=int((files.gain>0).sum()),files=len(files)))
    return pd.DataFrame(datasets)


def fit(seed,arm,width,d,dev,plan):
    torch.manual_seed(seed)
    net=Wave(width).to(device="cuda",memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00003)
    cfg=dict(arm=arm,width=width,seed=seed,params=sum(p.numel() for p in net.parameters()),source=sha(Path(__file__)),
             prefix_predictor=d["short_sha"],pool=d["pool"],schedule=hashlib.sha256(json.dumps(plan).encode()).hexdigest())
    selected,end,curvefile=paths(arm,seed,width)
    first,best,elapsed=0,-np.inf,0.;curve=[]
    if end.exists():
        ck=torch.load(end,map_location="cpu");assert ck["config"]==cfg
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        first,best,elapsed,curve=(ck[k] for k in ("step","best","elapsed","curve"))
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
    losses=[];clock=perf_counter()
    for step in range(first+1,STEPS+1):
        ids=plan[step-1]
        pred=net(batch_features(d,ids,arm));y=d["e"][ids]
        loss=(pred-(y-y.mean(2,keepdim=True))).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step();sched.step();losses.append(float(loss.detach()))
        if step%160==0:
            elapsed+=perf_counter()-clock
            stats=summary(assess(net,arm,dev));score=stats.query('condition=="equal_Re" and lo==21 and hi==200').iloc[0].gain_pct
            curve.append(dict(step=step,seconds=elapsed,loss=np.mean(losses),gain_pct=score));losses.clear()
            if score>best:
                best=score;atomic_save(dict(config=cfg,step=step,best=best,model=net.state_dict()),selected)
            atomic_save(dict(config=cfg,step=step,best=best,curve=curve,elapsed=elapsed,model=net.state_dict(),optimizer=opt.state_dict(),
                        scheduler=sched.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),end)
            pd.DataFrame(curve).to_csv(curvefile,index=False);print("wave",seed,arm,width,step,score,flush=True);clock=perf_counter()
    net.load_state_dict(torch.load(selected,map_location="cpu")["model"])
    for role,data in (("fit",d),("dev",dev)):
        for action in ((None,"reverse_initial","reverse_current") if arm=="signed" and role=="dev" else (None,)):
            rows=assess(net,arm,data,action)
            stem=f"{TAG}_wave_{arm}_w{width}_{seed}_{role}_{action or 'normal'}"
            rows.to_csv(ROOT/"results"/(stem+".csv.gz"),index=False)
            summary(rows).to_csv(ROOT/"results"/(stem+"_summary.csv"),index=False)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser();p.add_argument("--seeds",type=int,nargs="+",default=[42,7])
    p.add_argument("--width",type=int,default=16);p.add_argument("--arms",choices=ARMS,nargs="+",default=ARMS)
    a=p.parse_args()
    for seed in a.seeds:
        d,dev=(prepare(seed,r) for r in ("fit","dev"))
        cond=np.array([r[2] for r in d["cases"]]);prob=np.array([1/(cond==v).sum() for v in cond]);prob/=prob.sum()
        rng=np.random.default_rng(seed+311)
        plan=[(10*rng.choice(len(cond),BATCH,p=prob)+rng.integers(0,10,BATCH)).tolist() for _ in range(STEPS)]
        for arm in a.arms:fit(seed,arm,a.width,d,dev,plan)
