"""Predict the future change of the remaining error using only information through the release date."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import sha
from .data import ROOT
from .full_residual_train import atomic_save
from .residual_change import dataset
from .residual_change_data import TAG

ARMS=("signed","magnitude","current","measured")
LEADS=(1,2,4)
UPDATES=480


def prepare(d):
    x=d["x"].mean(3)
    # h in normalized native units, p-h and q-p in common physical residual units.
    h, p_minus_h, q_minus_p, _=x.split(2,dim=2)
    from flow import CHECKPOINT
    from .simple_res_dynamics import SCALE
    scale=torch.load(CHECKPOINT,map_location="cpu")["normalization"]["std"].cuda().reshape(1,1,2,1,1)/SCALE
    q=h*scale+p_minus_h+q_minus_p
    return dict(current=x[:,:,:6],velocity=q,correction=q_minus_p,error=d["e"].mean(3),
                base=d["mse"],cases=d["config"]["episodes"],pool=d["config"]["pool"])


class Anticipate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(10,16,5,padding=2),nn.SiLU(),
                               nn.Conv2d(16,16,3,padding=2,dilation=2),nn.SiLU(),
                               nn.Conv2d(16,6,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,features):
        return self.net(features.contiguous(memory_format=torch.channels_last)).unflatten(1,(3,2))


def inputs(d,ids,n,arm):
    q,c=d["velocity"],d["correction"]
    delta_q=q[ids,n]-q[ids,n-2]
    delta_c=c[ids,n]-c[ids,n-2]
    if arm=="current":
        delta_q=q[ids,n]-q[ids,n]
        delta_c=c[ids,n]-c[ids,n]
    elif arm=="magnitude":
        delta_q,delta_c=delta_q.abs(),delta_c.abs()
    elif arm=="measured":
        # Offline-only comparator: replace the two predicted correction channels with measured remaining-error change.
        delta_c=d["error"][ids,n]-d["error"][ids,n-2]
    return torch.cat((d["current"][ids,n],delta_q,delta_c),1)


def targets(d,ids,n):
    delta=torch.stack([d["error"][ids,n+lag]-d["error"][ids,n] for lag in LEADS],1)
    return delta


@torch.inference_mode()
def assess(net,d):
    rows=[]
    for start in range(0,len(d["cases"]),8):
        ids=list(range(start,min(start+8,len(d["cases"]))))
        for n in range(2,6):
            pred=net(inputs(d,ids,n,net.arm))
            actual=targets(d,ids,n)
            m=lambda t:t.mean((2,3,4))
            a=m(actual.square());b=m(pred.square());dot=m(pred*actual)
            base=torch.stack([d["base"][ids,n+l] for l in LEADS],1)
            packed=torch.stack((a,b,dot,2*dot-b,base),2).cpu().tolist()
            for case,measurements in zip(d["cases"][start:start+len(ids)],packed):
                for span,values in zip(LEADS,measurements):
                    rows.append(dict(file=case[0],origin=case[1],condition=case[2],issued_through=(n+1)*20,
                                     lead=span*20,**dict(zip(("energy","pred_energy","dot","gain","base"),values))))
    return pd.DataFrame(rows)


def summary(d):
    cols=["energy","pred_energy","dot","gain","base"]
    q=d.groupby(["lead","condition","file"])[cols].mean().groupby(["lead","condition"]).mean()
    eq=q.groupby("lead").mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat((q,eq)).reset_index()
    s["r2_pct"]=100*s.gain/s.energy
    s["cos"]=s["dot"]/(s.pred_energy*s.energy).pow(.5)
    s["gain_pp"]=100*s.gain/s.base
    return s


def fit(seed,arm,train,dev,plan):
    torch.manual_seed(seed)
    net=Anticipate().to(device="cuda",memory_format=torch.channels_last);net.arm=arm
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1.e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.00003)
    stem=f"{TAG}_anticipation_{arm}_{seed}"
    selected,end=[ROOT/"weights"/(stem+ext+".pt") for ext in ("","_resume")]
    cfg=dict(seed=seed,arm=arm,source=sha(Path(__file__)),pool=train["pool"],
             plan=hashlib.sha256(json.dumps(plan).encode()).hexdigest(),leads=LEADS)
    best=-np.inf;first=0;curve=[];elapsed=0.
    if end.exists():
        ck=torch.load(end,map_location="cpu")
        assert ck["config"]==cfg
        first,best,curve,elapsed=(ck[k] for k in ("step","best","curve","seconds"))
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
    clock=perf_counter();losses=[]
    for step in range(first+1,UPDATES+1):
        ids,n=plan[step-1]
        n=torch.tensor(n,device="cuda")
        pred=net(inputs(train,ids,n,arm));y=targets(train,ids,n)
        loss=(pred-y).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step();sched.step()
        losses.append(float(loss.detach()))
        if step%160==0:
            elapsed+=perf_counter()-clock
            s=summary(assess(net,dev)).query('condition=="equal_Re"')
            value=s.r2_pct.mean()
            curve.append(dict(step=step,seconds=elapsed,train_loss=np.mean(losses),mean_r2_pct=value))
            losses.clear()
            if value>best:
                best=value;atomic_save(dict(config=cfg,step=step,model=net.state_dict()),selected)
            atomic_save(dict(config=cfg,step=step,best=best,seconds=elapsed,curve=curve,model=net.state_dict(),
                        optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all()),end)
            pd.DataFrame(curve).to_csv(ROOT/"results"/(stem+"_curve.csv"),index=False)
            clock=perf_counter()
    net.load_state_dict(torch.load(selected,map_location="cpu")["model"])
    for name,d in (("fit",train),("dev",dev)):
        rows=assess(net,d)
        rows.to_csv(ROOT/"results"/(stem+"_"+name+".csv.gz"),index=False)
        s=summary(rows).assign(arm=arm,seed=seed)
        s.to_csv(ROOT/"results"/(stem+"_"+name+"_summary.csv"),index=False)
        print(seed,arm,name,s.query('condition=="equal_Re"')[["lead","r2_pct","cos"]].round(3).values.tolist(),flush=True)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=p.parse_args()
    for seed in args.seeds:
        train,dev=(prepare(dataset(seed,role)) for role in ("fit","dev"))
        cond=np.array([c[2] for c in train["cases"]])
        prob=np.array([1/(cond==v).sum() for v in cond]);rng=np.random.default_rng(seed+2617)
        plan=[(rng.choice(len(cond),16,p=prob/prob.sum()).tolist(),rng.integers(2,6,16).tolist()) for _ in range(UPDATES)]
        for arm in ARMS:fit(seed,arm,train,dev,plan)
