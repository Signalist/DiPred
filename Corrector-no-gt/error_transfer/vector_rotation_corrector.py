"""Test learned velocity-update direction at the original single-trajectory budget."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT
from .full_residual_train import atomic_save
from .simple_res_dynamics import SCALE, issue
from .six_window_feedback import LEADS, STEPS, assess, initial, paths as matched_paths, training_plan, unroll
from .vector_contrast_probe import quarter_turn

TAG = "vector_rotation_corrector"
ARMS = ("ordered", "amplitude", "shared_angle")
ACTIONS = ("normal", "no_angle", "reverse", "window_angle")
TILE = 4
FRAMES = 5
R = ROOT/"results"


class VectorCorrector(nn.Module):
    def __init__(self, base, arm):
        super().__init__()
        self.base = base
        self.arm = arm
        self.action = "normal"

    def forward(self, history, raw):
        offset=[]

        def read(i, displacement, gain, message):
            if i==0:
                offset.append(displacement/4)

        self.base.observe = read
        try:
            applied = self.base(history,raw)
        finally:
            self.base.observe = None
        stage = F.avg_pool3d(offset[0],(FRAMES,TILE,TILE))
        strength, direction = stage.split(1,dim=1)
        if self.arm=="amplitude":
            strength = (strength+direction)*.5
            direction = torch.zeros_like(direction)
        if self.arm=="shared_angle" or self.action=="window_angle":
            direction = direction.mean(2,keepdim=True).expand_as(direction)
        if self.action=="no_angle":
            direction = torch.zeros_like(direction)
        elif self.action=="reverse":
            direction = -direction

        def expand(x):
            return x.repeat_interleave(FRAMES,2).repeat_interleave(TILE,3).repeat_interleave(TILE,4)

        angle = math.pi*.5*expand(direction)
        strength = 1+.5*expand(strength)
        return strength*(angle.cos()*applied+angle.sin()*quarter_turn(applied))


def paths(arm, seed):
    name=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/f"{name}.pt",ROOT/"weights"/f"{name}_resume.pt",R/f"{name}_curve.csv"


def training_digest(plan):
    identities=[([(row["file"],row["start"]) for row in batch],burn) for batch,burn in plan]
    return hashlib.sha256(json.dumps(identities).encode()).hexdigest()


def prepare(native, arm, seed):
    base,digest=initial(native,"full",seed)
    return VectorCorrector(base,arm),digest


def fit(native,ds,dev,arm,seed):
    plan=training_plan(ds,seed)
    model,parent=prepare(native,arm,seed)
    model.train()
    params=sum(p.numel() for p in model.parameters())
    reference=torch.load(matched_paths("simple_full",seed)[1],map_location="cpu")
    signature=training_digest(plan)
    assert params==reference["config"]["params"]==3042 and signature==reference["config"]["schedule"]
    config=dict(arm=arm,seed=seed,parent=parent,parameters=params,schedule=signature,
                code=sha(Path(__file__)),backbone=sha(CHECKPOINT),steps=STEPS,unroll=LEADS)
    chosen,last,curvefile=paths(arm,seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=1e-5)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00003)
    first,best,elapsed,calls,curve=0,np.inf,0.,0,[]
    if last.exists():
        saved=torch.load(last,map_location="cpu")
        assert saved["config"]==config
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        first,best,elapsed,calls,curve=[saved[k] for k in ("step","best","seconds","calls","curve")]

    def select(step, record):
        nonlocal best
        scored,_=assess(native,model,dev,arm,seed)
        mse=scored.query("t>=20").groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()
        curve.append(dict(step=step,mse=mse,calls=calls,seconds=elapsed,**record))
        if mse<best:
            best=mse
            atomic_save(dict(config=config,model=model.state_dict(),step=step,mse=mse),chosen)
        print(seed,arm,step,mse,flush=True)

    if first==0:
        select(0,{"loss":float("nan"),"grad":float("nan")})
    tick=perf_counter()
    training=[]
    for step,(batch,burn) in enumerate(plan[first:],first+1):
        values=ds.load(batch,20*(burn+LEADS))
        history=values[:,:,:20].contiguous()
        with torch.no_grad():
            for _ in range(burn):
                history,_=issue(model,native,history,"simple")
        opt.zero_grad(set_to_none=True)
        loss=0.
        for released,j in unroll(model,native,history,burn,"full"):
            target=values[:,:,20+20*j:40+20*j]
            loss=loss+((released-target)/SCALE).square().mean()/LEADS
        loss.backward()
        gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        calls+=4*len(batch)*(burn+LEADS)
        training.append((float(loss.detach()),float(gradient)))
        if step%80==0:
            elapsed+=perf_counter()-tick
            a,b=np.mean(training,axis=0)
            select(step,{"loss":a,"grad":b})
            atomic_save(dict(config=config,model=model.state_dict(),step=step,best=best,curve=curve,calls=calls,
                seconds=elapsed,optimizer=opt.state_dict(),scheduler=lr.state_dict(),rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all()),last)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            training.clear()
            tick=perf_counter()
    assert calls==reference["calls"]


def score(native, dev, arm, seed, extra, actions):
    file,last,_=paths(arm,seed)
    assert torch.load(last,map_location="cpu")["step"]==STEPS
    model,parent=prepare(native,arm,seed)
    ck=torch.load(file,map_location="cpu")
    assert ck["config"]["parent"]==parent
    model.load_state_dict(ck["model"])
    model.eval()
    for action in actions:
        model.action=action
        windows,parts=assess(native,model,dev,arm,seed,200 if extra else 400,extra,True)
        name=f"{TAG}_{arm}_{seed}_{'extra' if extra else 'dev'}_{action}"
        for data, label in ((windows,"windows"),(parts,"parts")):
            data.assign(weight_sha256=sha(file)).to_csv(R/f"{name}_{label}.csv.gz",index=False)
        print(name,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("train","score"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,7))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--actions",nargs="+",choices=ACTIONS,default=("normal",))
    p.add_argument("--extra",action="store_true")
    a=p.parse_args()
    native=Native()
    dev=Episodes("dipred","dev")
    ds=Episodes("dipred","fit") if a.task=="train" else None
    for seed in a.seeds:
        for arm in a.arms:
            if a.task=="train":
                fit(native,ds,dev,arm,seed)
            else:
                score(native,dev,arm,seed,a.extra,a.actions)
