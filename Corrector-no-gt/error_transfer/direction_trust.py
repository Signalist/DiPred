"""Learn when to use a past sign, with a matched readout restricted to current-sign magnitudes."""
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

from flow import sha
from .data import ROOT
from .direction_trust_data import TAG, paths as inputs
from .full_residual_train import atomic_save

ARMS=("signed","amplitude")
STEPS=480
BATCH=16


class Trust(nn.Module):
    def __init__(self,arm,width=8):
        super().__init__()
        self.arm=arm
        self.net=nn.Sequential(nn.Conv3d(14,width,3,padding=1),nn.SiLU(),
                               nn.Conv3d(width,width,3,padding=1),nn.SiLU(),nn.Conv3d(width,2,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias,float(np.arctanh(.5)))

    def forward(self,x):
        value=self.net(x.contiguous(memory_format=torch.channels_last_3d)).tanh()
        return value.abs() if self.arm=="amplitude" else value


def files(arm,seed,width):
    stem=f"{TAG}_{arm}_w{width}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),ROOT/"results"/(stem+"_curve.csv")


def dataset(seed,role):
    path,manifest=inputs(seed,role)
    assert sha(path)==json.loads(manifest.read_text())["sha256"]
    d=torch.load(path,map_location="cpu")
    return {k:v.flatten(0,1).cuda() if torch.is_tensor(v) else v for k,v in d.items()}


def gain(value,power,dot):
    move=value-1.
    return 2*move*dot-move.square()*power


def oracle(power,dot,floor=0):
    return (1+dot/power.clamp_min(1e-24)).clamp(floor,1.)


def schedule(cases,seed):
    re=np.array([c[2] for c in cases])
    prob=np.array([1/(re==v).sum() for v in re]);prob/=prob.sum()
    rng=np.random.default_rng(seed+241)
    return [(9*rng.choice(len(cases),BATCH,p=prob)+rng.integers(0,9,size=BATCH)).tolist() for _ in range(STEPS)]


@torch.inference_mode()
def assess(ds,net,with_oracles=True):
    cases=ds["config"]["cases"]; rows=[]
    for start in range(0,len(ds["base"]),16):
        sl=slice(start,start+16)
        p,d,base=(ds[k][sl] for k in ("power","dot","base"))
        s=net(ds["features"][sl])
        choices={"learned":s,"keep_predicted_magnitude":s.abs(),"always_previous":-torch.ones_like(s)}
        if with_oracles:
            for size in (1,4):
                pool=lambda v:F.avg_pool3d(v,(1,size,size)) if size!=1 else v
                large=lambda v:v.repeat_interleave(size,3).repeat_interleave(size,4)
                for arm,floor in (("signed",-1.),("amplitude",0.)):
                    choices[f"oracle_{arm}_tile{size}"]=large(oracle(pool(p),pool(d),floor))
        preference=-(p+d)
        for name,factor in choices.items():
            m=lambda v:v.mean((1,2,3,4))
            older=factor<0
            values=torch.stack((base,m(gain(factor,p,d)),m(p),m(older*p),
                               m(preference.abs()),m(((preference>0)==older)*preference.abs()),
                               m(2*preference*(older.float())),m((older & (p>0)).float()),m((p>0).float())),1).cpu().tolist()
            for idx,record in enumerate(values,start):
                file,origin,re=cases[idx//9]
                rows.append(dict(file=file,origin=origin,condition=re,t=20+20*(idx%9),choice=name,
                            **dict(zip(("base","gain","power","reversed_power","preference_weight",
                                        "correct_weight","signed_decision_half_gain","reversed_count","active_count"),record))))
    return pd.DataFrame(rows)


def macro(records):
    cols=["base","gain","power","reversed_power","preference_weight","correct_weight","reversed_count","active_count"]
    f=records.groupby(["choice","condition","file"])[cols].mean()
    b=f.groupby(level=[0,1]).mean()
    eq=b.groupby(level=0).mean().assign(condition="equal_Re").set_index("condition",append=True)
    v=pd.concat((b,eq)).reset_index()
    v["gain_pct"]=100*v.gain/v.base
    v["reverse_energy_pct"]=100*v.reversed_power/v.power
    v["decision_accuracy_pct"]=100*v.correct_weight/v.preference_weight
    v["reverse_cell_pct"]=100*v.reversed_count/v.active_count
    return v


def fit(seed,arm,width,train,dev,plan):
    torch.manual_seed(seed)
    net=Trust(arm,width).to(device="cuda",memory_format=torch.channels_last_3d)
    selected,end,curvefile=files(arm,seed,width)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00004)
    norm=float(train["dot"].abs().mean()+train["power"].mean())
    cfg=dict(seed=seed,arm=arm,width=width,source=sha(Path(__file__)),pool=train["config"]["pool_sha256"],
             dataset_source=train["config"]["source"],norm=norm,schedule=hashlib.sha256(json.dumps(plan).encode()).hexdigest())
    first,best,elapsed=0,-float("inf"),0.;curve=[]
    if end.exists():
        ck=torch.load(end,map_location="cpu")
        assert ck["config"]==cfg
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        first,best,elapsed,curve=(ck[k] for k in ("step","best","elapsed","curve"))
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
    losses=[];clock=perf_counter()
    for step in range(first+1,STEPS+1):
        ids=plan[step-1]
        s=net(train["features"][ids])
        loss=-gain(s,train["power"][ids],train["dot"][ids]).mean()/norm
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step();sched.step();losses.append(float(loss.detach()))
        if step%160==0:
            elapsed+=perf_counter()-clock
            stats=macro(assess(dev,net,False)).query('condition=="equal_Re" and choice=="learned"').iloc[0]
            value=stats.gain_pct
            curve.append(dict(step=step,gain_pct=value,train_loss=np.mean(losses),elapsed=elapsed))
            losses.clear()
            if value>best:
                best=value
                atomic_save(dict(config=cfg,model=net.state_dict(),step=step,best=best),selected)
            atomic_save(dict(config=cfg,model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                            step=step,curve=curve,elapsed=elapsed,best=best),end)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print(seed,arm,width,step,value,stats.reverse_energy_pct,flush=True)
            clock=perf_counter()
    net.load_state_dict(torch.load(selected,map_location="cpu")["model"])
    for role,d in (("fit",train),("dev",dev)):
        rows=assess(d,net)
        stem=f"{TAG}_{arm}_w{width}_{seed}_{role}"
        rows.to_csv(ROOT/"results"/(stem+".csv.gz"),index=False)
        macro(rows).to_csv(ROOT/"results"/(stem+"_summary.csv"),index=False)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7]);p.add_argument("--width",type=int,default=8)
    a=p.parse_args()
    for seed in a.seeds:
        train,dev=(dataset(seed,role) for role in ("fit","dev"))
        plan=schedule(train["config"]["cases"],seed)
        for arm in ARMS:fit(seed,arm,a.width,train,dev,plan)
