"""Identify a spatial velocity-increment law from observed transitions in the initial twenty physical frames."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from flow import sha
from .data import Episodes, ROOT
from .full_residual_motion_state import Dense
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


TAG = "full_residual_prefix_law"
BASIS = 8
SUPPORT = (1,4,7,10,13,16)


class LocalLaw(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.stem=nn.Sequential(nn.Conv2d(12,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
                                nn.Conv2d(32,32,3,dilation=2,padding=2),nn.GroupNorm(4,32),nn.SiLU(),
                                nn.Conv2d(32,32,3,padding=1),nn.SiLU())
        self.head=nn.Conv2d(32,2*(BASIS+1),1)
        self.context=nn.Sequential(nn.Linear(32+4,40),nn.SiLU(),nn.Linear(40,BASIS))
        nn.init.normal_(self.head.weight,std=.02)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.context[-1].bias)

    def normalization(self,x):
        mean=x.mean(2)
        wave=(x-mean[:,:,None]).square().mean((1,2,3,4)).clamp_min(.004**2).sqrt()
        speed=x.square().mean((1,2,3,4)).clamp_min(.02**2).sqrt()
        delta=x.diff(dim=2).square().mean((1,2,3,4)).clamp_min(.0006**2).sqrt()
        return mean,wave,speed,delta

    def basis(self,previous,current,ctx):
        # previous,current are consecutive frames at any physically available query state.
        mean,wave,speed,delta=ctx
        n,c,t,h,w=current.shape
        one=torch.ones_like(current[:,:1])
        def scale(s):
            return s[:,None,None,None,None]
        xx=one*torch.linspace(-1,1,w,device=current.device)[None,None,None,None,:]
        yy=one*torch.linspace(-1,1,h,device=current.device)[None,None,None,:,None]
        u=(current-mean[:,:,None])/scale(wave)
        du=(current-previous)/scale(delta)
        mu=(mean/speed[:,None,None,None])[:,:,None].expand_as(u)
        # Local mean-flow components and instantaneous velocity are both available at release.
        fields=torch.cat((u,du,mu,current/scale(speed),one*scale((wave/.02).log()),
                          one*scale((delta/.01).log()),yy,xx),1)
        enc=self.stem(fields.transpose(1,2).reshape(n*t,12,h,w))
        z=self.head(enc).reshape(n,t,BASIS+1,2,h,w).permute(0,2,3,1,4,5)
        shared=.55*du+z[:,0]
        return shared,z[:,1:],enc.reshape(n,t,32,h,w)

    def initialize(self,prefix,action="normal"):
        ctx=self.normalization(prefix)
        t=torch.tensor(SUPPORT,device=prefix.device)
        shared,basis,enc=self.basis(prefix[:,:,t-1],prefix[:,:,t],ctx)
        unit=ctx[-1][:,None,None,None,None]
        true_delta=(prefix[:,:,t+1]-prefix[:,:,t])/unit
        # Preserve the empirical distribution of increments while severing its pairing with the current velocity.
        if action=="unpaired":
            true_delta=true_delta.roll(3,2)
        tstats=(true_delta.square().mean((2,3,4))).clamp_min(1e-8).log()
        stats=torch.cat((enc.mean((1,3,4)),tstats,(ctx[1]/.02).log()[:,None],(ctx[2]/.2).log()[:,None]),1)
        prior=self.context(stats)
        if self.mode=="adapt":
            a=basis.flatten(2)
            b=(true_delta-shared).flatten(1)
            normal=(a@a.mT)/a.size(-1)
            rhs=(a@b[:,:,None])[:,:,0]/a.size(-1)
            diag=normal.diagonal(dim1=1,dim2=2).mean(1).clamp_min(.0001)
            ridge=.12*diag+.0005
            eye=torch.eye(BASIS,device=a.device)[None]
            alpha=torch.linalg.solve(normal+ridge[:,None,None]*eye,rhs+ridge[:,None]*prior)
        else:
            alpha=prior
        if action=="prior":
            alpha=prior
        return ctx,alpha

    def step(self,prev,now,state):
        ctx,alpha=state
        shared,basis,_=self.basis(prev,now,ctx)
        return (shared+(basis*alpha[:,:,None,None,None,None]).sum(1))*ctx[-1][:,None,None,None,None]


def path(mode,seed):
    return ROOT/"weights"/f"{TAG}_{mode}_{seed}.pt"


def sample(ds,ids,starts,offset,query_len):
    ids,starts,offset=[torch.as_tensor(v,device="cuda",dtype=torch.long) for v in (ids,starts,offset)]
    def get(t,n):
        return ds.v[ids[:,None],t[:,None]+torch.arange(n,device="cuda")].transpose(1,2)
    return get(starts,20),get(starts+18+offset,query_len+2)


def rollout(model,state,seq,horizon):
    prev,now=seq[:,:,:1],seq[:,:,1:2]
    pred=[]
    for _ in range(horizon):
        new=now+model.step(prev,now,state)
        pred.append(new)
        prev,now=now,new
    return torch.cat(pred,2)


def train(ds,mode,seed,steps):
    rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=LocalLaw(mode).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00007)
    cfg=dict(mode=mode,seed=seed,steps=steps,batch=12,source_sha=sha(Path(__file__)),
             fit=[ds.rows[i]["file"] for i in ds.train],support=SUPPORT)
    dest=path(mode,seed); resume=dest.with_name(dest.stem+"_resume.pt")
    first,curve=0,[]
    if resume.exists():
        ck=torch.load(resume,map_location="cpu");assert ck["config"]==cfg
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["schedule"])
        rng.bit_generator.state=ck["numpy"];torch.set_rng_state(ck["cpu"]);torch.cuda.set_rng_state_all(ck["cuda"])
        first,curve=ck["step"],ck["curve"]
    for s in range(first+1,steps+1):
        n=cfg["batch"];ids=rng.choice(ds.train,n,p=ds.prob)
        gap=rng.choice((0,5,20,60,120,180),n,p=[.13,.12,.2,.2,.2,.15])
        ticks=4 if s%4 else 8
        starts=(rng.random(n)*(ds.length[ids]-20-gap-ticks+1)).astype(int)
        x,q=sample(ds,ids,starts,gap,ticks)
        state=model.initialize(x)
        estimates=rollout(model,state,q,ticks)
        delta=state[0][-1].square()
        velocity_error=estimates-q[:,:,2:]
        change_error=torch.cat((q[:,:,1:2],estimates),2).diff(dim=2)-q[:,:,1:].diff(dim=2)
        loss=(velocity_error.square().mean((1,2,3,4))/delta/ticks + .6*change_error.square().mean((1,2,3,4))/delta).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.))
        if not np.isfinite(grad):raise FloatingPointError((s,grad))
        opt.step();sched.step()
        curve.append((s,float(loss.detach()),grad,float(state[1].detach().square().mean().sqrt())))
        if s%300==0 or s==steps:
            atomic_save(dict(config=cfg,model=model.state_dict(),optimizer=opt.state_dict(),schedule=sched.state_dict(),
                             step=s,curve=curve,numpy=rng.bit_generator.state,cpu=torch.get_rng_state(),
                             cuda=torch.cuda.get_rng_state_all()),resume)
    atomic_save(dict(config=cfg,model=model.state_dict()),dest)
    pd.DataFrame(curve,columns=["step","loss","grad","rms_alpha"]).to_csv(ROOT/"results"/(dest.stem+"_curve.csv"),index=False)
    return model.eval()


@torch.inference_mode()
def physical(ds,model,seed):
    rows=[]
    for i,info in enumerate(ds.rows):
        starts=np.linspace(0,ds.length[i]-236,12).astype(int)
        x,q=sample(ds,np.full_like(starts,i),starts,np.full_like(starts,120),24)
        for action in (("normal","unpaired","prior","other_origin") if model.mode=="adapt" else ("normal",)):
            ctx,alpha=model.initialize(x,"normal" if action=="other_origin" else action)
            if action=="other_origin":
                alpha=alpha.roll(len(x)//2,0)
            estimates=rollout(model,(ctx,alpha),q,24)
            pred_delta=torch.cat((q[:,:,1:2],estimates),2).diff(dim=2)
            true_delta=q[:,:,1:].diff(dim=2)
            for tick in (1,2,5,10,20,24):
                t=tick-1
                a,b=true_delta[:,:,t],pred_delta[:,:,t]
                for j,r in enumerate(starts):
                    d=(a[j]-b[j]).square().mean()
                    pers=(a[j]-(q[j,:,1]-q[j,:,0])).square().mean()
                    rows.append(dict(file=info["file"],condition=info["re"],origin=r,action=action,tick=tick,
                         role="held" if ds.held[i] else "fit",mse=float(d),ref=float(a[j].square().mean()),
                         persistence=float(pers),velocity_mse=float((estimates[j,:,t]-q[j,:,t+2]).square().mean()),
                         velocity_ref=float((q[j,:,1]-q[j,:,t+2]).square().mean())))
    d=pd.DataFrame(rows); keys=["role","action","tick"]; vals=["mse","ref","persistence","velocity_mse","velocity_ref"]
    re=d.groupby(keys+["condition","file"])[vals].mean().groupby(keys+["condition"]).mean()
    eq=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat((re,eq)).reset_index()
    s=s.assign(increment_skill_pct=100*(1-s.mse/s.ref),velocity_skill_pct=100*(1-s.velocity_mse/s.velocity_ref))
    tag=path(model.mode,seed).stem
    d.to_csv(ROOT/"results"/(tag+"_physical.csv.gz"),index=False)
    s.to_csv(ROOT/"results"/(tag+"_physical_summary.csv"),index=False)
    print(tag,s.query('role=="held" and condition=="equal_Re"').pivot(index="tick",columns="action",
            values="increment_skill_pct").round(2).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--modes",nargs="+",default=["adapt","context"],choices=["adapt","context"])
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);p.add_argument("--steps",type=int,default=1200)
    args=p.parse_args()
    configure("cuda");ds=Dense(Episodes("dipred","fit"))
    for seed in args.seeds:
        for mode in args.modes:
            physical(ds,train(ds,mode,seed,args.steps),seed)
