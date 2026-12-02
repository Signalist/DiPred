"""Train a recurrent correction at the frozen strong forecast, with or without gradients from later releases."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from flow import CHECKPOINT, sha
from .data import Episodes, ROOT, groups
from .full_residual import draw
from .full_residual_learned_release import summarize
from .full_residual_smoother_data import pool
from .full_residual_train import atomic_save, random_batch
from .metrics import record
from .single_forecast import Forecast
from wake_audit.evaluate import configure


class GradDraw:
    def __init__(self,native):
        self.native=native

    def draw(self,h,seeds=None,capture=False):
        if seeds is not None or capture:
            raise ValueError("expected the original zero-start draw")
        self.field=draw(self.native,h)
        return self.field,[]


class Correction(nn.Module):
    """A spatial error state, updated four times within each released 20-frame block."""
    def __init__(self,width=24):
        super().__init__()
        self.width=width
        self.history=nn.Sequential(nn.Conv2d(25,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1))
        self.step=nn.Sequential(nn.Conv2d(2*width+20,width,3,padding=1),nn.GroupNorm(4,width),nn.SiLU(),
                                nn.Conv2d(width,2*width,3,padding=2,dilation=2))
        self.rebase=nn.Conv2d(2*width,width,1)
        self.read=nn.Conv2d(width,10,1)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)

    def prepare(self,x):
        a=pool(x)
        mu=a.mean(2,keepdim=True)
        unit=(a-mu).square().mean((1,2,3,4),keepdim=True).clamp_min(.004**2).sqrt()
        speed=a.square().mean((1,2,3,4),keepdim=True).clamp_min(.02**2).sqrt()
        init=((a-mu)/unit).unflatten(2,(4,5)).mean(3).flatten(1,2)
        return mu,unit,speed,init

    def forward(self,ctx,h,b,p,state,j):
        mu,unit,speed,init=ctx
        h,b,p=[pool(v) for v in (h,b,p)]
        blocks=((h-mu)/unit).unflatten(2,(4,5)).mean(3).flatten(1,2)
        one=torch.ones_like(h[:,0,:1])
        x=torch.linspace(-1,1,h.size(-1),device=h.device)[None,None,None,:]
        y=torch.linspace(-1,1,h.size(-2),device=h.device)[None,None,:,None]
        ctx=self.history(torch.cat((init,blocks,mu[:,:,0]/speed[:,:,0],(p-b).mean(2)/unit[:,:,0],
                                    one*(unit[:,:,0]/.02).log(),one*(speed[:,:,0]/.2).log(),
                                    one*(j/(j+3)),one*x,one*y),1))
        if state is None:
            state=torch.zeros_like(ctx)
        # Re-express the carried state in the context of the new proposal.
        state=state*self.rebase(torch.cat((state,ctx),1)).sigmoid()
        current=((p-mu)/unit).unflatten(2,(4,5))
        gap=((b-p)/unit).unflatten(2,(4,5))
        pieces=[]
        for k in range(4):
            z=torch.cat((ctx,state,current[:,:,k].flatten(1,2),gap[:,:,k].flatten(1,2)),1)
            gate,value=self.step(z).chunk(2,1)
            state=state+gate.sigmoid()*(value.tanh()-state)
            pieces.append(self.read(state).unflatten(1,(2,5)))
        delta=torch.cat(pieces,2)*unit
        high=F.interpolate(delta.flatten(1,2),scale_factor=2,mode="bilinear",align_corners=False)
        return high.unflatten(1,(2,20)),state


class Release:
    def __init__(self,cell):
        self.model=Forecast()
        self.draw=GradDraw(self.model.gain.path.native.native)
        self.model.gain.path.native=self.draw
        self.cell=cell

    def begin(self,x,H,excluded=None):
        self.model.gain.begin(x,H,self.model.mode,excluded)
        self.ctx=self.cell.prepare(x)
        self.state=None

    def window(self,j,reset=False):
        gain=self.model.gain
        h=gain.path.strong.h
        p,f=gain.predict(20*j,None,self.model.action)
        p=gain.release(20*j,p,f,self.model.cal,self.model.w,self.model.action)
        delta,self.state=self.cell(self.ctx,h,self.draw.field,p,None if reset else self.state,j)
        v=(p+delta).contiguous()
        gain.path.strong.h=v
        return v


def path(arm,seed):
    return ROOT/"weights"/f"full_residual_feedback_risk_{arm}_{seed}.pt"


def cut(policy):
    policy.model.gain.path.strong.h=policy.model.gain.path.strong.h.detach()
    policy.state=policy.state.detach()


@torch.inference_mode()
def validate(policy,data,seed,arm,H,reset=False):
    rows=[]
    for batch in groups(data.cases(H,"dev"),4):
        seq=data.load(batch,H)
        policy.begin(seq[:,:,:20].contiguous(),H)
        calls=[]
        hook=policy.draw.native.net.net.register_forward_pre_hook(lambda m,args:calls.append(int(args[1][0])))
        try:
            for j in range(H//20):
                v=policy.window(j,reset)
                record(rows,"dipred",seed,"dev",arm,batch,20*j,v,seq[:,:,20*j+20:20*j+40])
            assert calls==[99,66,33,0]*(H//20)
        finally:
            hook.remove()
    return pd.DataFrame(rows).assign(alpha=1.)


def fit(arm,seed,steps):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng=np.random.default_rng(seed)
    cell=Correction().cuda()
    policy=Release(cell)
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev")
    opt=torch.optim.AdamW(cell.parameters(),lr=.001,weight_decay=.0003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    asset=path(arm,seed)
    resume=asset.with_name(asset.stem+"_resume.pt")
    config=dict(arm=arm,seed=seed,steps=steps,batch=5,depth=3,code_sha=sha(Path(__file__)),native=sha(CHECKPOINT),
                source_files=[r["file"] for r in source.rows],dev_files=[r["file"] for r in dev.rows])
    start,best,best_step=0,float("inf"),0
    curve,milestones=[],[]
    spent=0.
    if resume.exists():
        ck=torch.load(resume,map_location="cpu")
        assert ck["config"]==config
        cell.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["schedule"])
        rng.bit_generator.state=ck["numpy"]
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state_all(ck["cuda"])
        start,best,best_step=ck["step"],ck["best"],ck["best_step"]
        curve,milestones,spent=ck["curve"],ck["milestones"],ck["training_seconds"]
    tic=perf_counter()
    for k in range(start+1,steps+1):
        # Matched trajectories and labels for the two optimization rules at initialization.
        # From the first update onward, each rule generates and scores its own history.
        batch=random_batch(source,rng,config["batch"])
        burn=int(rng.integers(0,8))
        seq=source.load(batch,20*(burn+3))
        x=seq[:,:,:20].contiguous()
        with torch.no_grad():
            policy.begin(x,200,[r["group"] for r in batch])
            for j in range(burn):
                policy.window(j)
        opt.zero_grad(set_to_none=True)
        losses=[]
        for j in range(burn,burn+3):
            if arm=="local" and policy.state is not None:
                cut(policy)
            v=policy.window(j)
            truth=seq[:,:,20*j+20:20*j+40]
            losses.append((v-truth).square().mean())
        loss=torch.stack(losses).mean()
        (loss*10000).backward()
        grad=float(torch.nn.utils.clip_grad_norm_(cell.parameters(),3))
        if not np.isfinite(grad):
            raise FloatingPointError((k,grad))
        opt.step()
        sched.step()
        curve.append(dict(step=k,burn=burn,first=float(losses[0].detach()),last=float(losses[-1].detach()),grad=grad,
                          files=[r["file"] for r in batch],starts=[r["start"] for r in batch]))
        if k in (steps//3,2*steps//3,steps):
            d=validate(policy,dev,seed,arm,200)
            ss=summarize(d).query('condition=="equal_Re" and lo==21 and hi==200').iloc[0]
            val=float(ss.mse)
            milestones.append(dict(step=k,mse=val,gain_pct=ss.gain_pct,wave_gain_pct=ss.wave_gain_pct))
            if val<best:
                best,best_step=val,k
                atomic_save(dict(config=config,model=cell.state_dict(),step=k),asset)
            print("step",arm,seed,k,"dev gain",round(ss.gain_pct,3),"wave",round(ss.wave_gain_pct,3),flush=True)
        if k%40==0 or k==steps:
            atomic_save(dict(config=config,model=cell.state_dict(),optimizer=opt.state_dict(),schedule=sched.state_dict(),
                             step=k,best=best,best_step=best_step,curve=curve,milestones=milestones,
                             numpy=rng.bit_generator.state,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),
                             training_seconds=spent+perf_counter()-tic),resume)
    cell.load_state_dict(torch.load(asset,map_location="cuda")["model"])
    base=ROOT/"results"/asset.stem
    records=[validate(policy,dev,seed,arm,400),validate(policy,dev,seed,arm+"_reset",400,True)]
    d=pd.concat(records,ignore_index=True)
    d.to_csv(str(base)+"_records.csv.gz",index=False)
    summarize(d).to_csv(str(base)+"_summary.csv",index=False)
    pd.DataFrame(milestones).to_csv(str(base)+"_selection.csv",index=False)
    pd.DataFrame(curve).to_csv(str(base)+"_curve.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arms",choices=["local","delayed"],nargs="+",default=["delayed","local"])
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    p.add_argument("--steps",type=int,default=360)
    args=p.parse_args()
    configure("cuda")
    for s in args.seeds:
        for arm in args.arms:
            fit(arm,s,args.steps)
