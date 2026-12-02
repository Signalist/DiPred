"""Learn a short physical-time prediction law and measure its signed errors inside a legal prefix."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import CHECKPOINT,sha
from .data import ROOT,Episodes,groups
from .full_residual_train import atomic_save
from .residual_change_data import segments
from .simple_res_dynamics import SCALE

TAG="prefix_innovation"
STEPS=640
BATCH=16


class LocalForecaster(nn.Module):
    def __init__(self,mean,std):
        super().__init__()
        self.register_buffer("mean",mean)
        self.register_buffer("std",std)
        self.net=nn.Sequential(nn.Conv2d(6,20,5,padding=2),nn.SiLU(),
                               nn.Conv2d(20,20,3,padding=2,dilation=2),nn.SiLU(),
                               nn.Conv2d(20,20,3,padding=4,dilation=4),nn.SiLU(),nn.Conv2d(20,2,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,three):
        a,b,c=three.unbind(2)
        features=torch.cat(((c-self.mean)/self.std,(b-a)/SCALE,(c-b)/SCALE),1)
        return c+SCALE*self.net(features.contiguous(memory_format=torch.channels_last))

    def innovations(self,four):
        # Both directions use only the same 20 frames, all already available.
        forward=(four[:,:,3]-self(four[:,:,:3]))/SCALE
        backward=(four[:,:,0]-self(four[:,:,1:].flip((2,))))/SCALE
        return .5*(forward+backward),.5*(forward-backward)


def build(seed):
    torch.manual_seed(seed)
    norm=torch.load(CHECKPOINT,map_location="cpu")["normalization"]
    return LocalForecaster(*(norm[k].reshape(1,2,1,1) for k in ("mean","std"))).to(
        device="cuda",memory_format=torch.channels_last)


def paths(seed):
    return (ROOT/"weights"/f"{TAG}_short_{seed}.pt",ROOT/"weights"/f"{TAG}_short_{seed}_resume.pt",
            ROOT/"results"/f"{TAG}_short_{seed}_curve.csv")


def training_plan(ds,seed):
    cond=np.array([r["re"] for r in ds.rows]);p=np.array([1/(cond==r).sum() for r in cond]);p/=p.sum()
    rng=np.random.default_rng(seed+8857);plan=[]
    for _ in range(STEPS):
        indices=rng.choice(len(ds.rows),BATCH,p=p)
        plan.append([dict(ds.rows[i],start=int(rng.integers(0,ds.rows[i]["frames"]-19))) for i in indices])
    return plan


@torch.inference_mode()
def measure(net,ds,role,seed):
    rows=[]
    for batch in groups(ds.cases(200,role,seed),8):
        h=segments(ds.load(batch,0))
        for order,four in (("forward",h),("reverse",h.flip((2,)))):
            y=four[:,:,3];base=four[:,:,2]
            v=net(four[:,:,:3]);m=lambda z:z.square().mean((1,2,3))
            for r,vals in zip(batch,torch.stack((m(v-y),m(base-y)),1).cpu().tolist()):
                rows.append(dict(file=r["file"],origin=r["start"],condition=r["re"],order=order,mse=vals[0],persistence=vals[1]))
    return pd.DataFrame(rows)


def train(ds,dev,seed):
    selected,end,curvefile=paths(seed);plan=training_plan(ds,seed)
    digest=hashlib.sha256(json.dumps([[(r["file"],r["start"]) for r in b] for b in plan]).encode()).hexdigest()
    cfg=dict(code=sha(Path(__file__)),seed=seed,steps=STEPS,batch=BATCH,plan=digest,scale=SCALE,backbone=sha(CHECKPOINT))
    net=build(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00005)
    first,best,elapsed=0,float("inf"),0.;curve=[]
    if end.is_file():
        ck=torch.load(end,map_location="cpu");assert ck["config"]==cfg
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        first,best,elapsed,curve=(ck[k] for k in ("step","best","elapsed","curve"))
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
    losses=[];clock=perf_counter()
    for step in range(first+1,STEPS+1):
        h=segments(ds.load(plan[step-1],0))
        # Both temporal orientations receive the same objective and role in the model.
        four=torch.cat((h,h.flip((2,))),0)
        loss=((net(four[:,:,:3])-four[:,:,3])/SCALE).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step();sched.step();losses.append(float(loss.detach()))
        if step%160==0:
            elapsed+=perf_counter()-clock
            v=measure(net,dev,"dev",seed)
            m=v.groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()
            if m<best:
                best=m;atomic_save(dict(config=cfg,model=net.state_dict(),step=step,best=best),selected)
            curve.append(dict(step=step,dev=m,train_loss=np.mean(losses),seconds=elapsed));losses.clear()
            atomic_save(dict(config=cfg,model=net.state_dict(),step=step,best=best,elapsed=elapsed,curve=curve,
                             optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),end)
            pd.DataFrame(curve).to_csv(curvefile,index=False);print("short",seed,step,m,flush=True);clock=perf_counter()
    net.load_state_dict(torch.load(selected,map_location="cpu")["model"])
    for role,data in (("fit",ds),("dev",dev)):
        measure(net,data,role,seed).to_csv(ROOT/"results"/f"{TAG}_short_{seed}_{role}.csv.gz",index=False)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    tr,dev=(Episodes("dipred",role) for role in ("fit","dev"))
    for seed in (42,7):train(tr,dev,seed)
