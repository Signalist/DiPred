"""Match the compact full-residual model's observations, parameter count and training rollouts."""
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

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT
from .full_residual import draw, weights
from .full_residual_rate import load_measured, sample_cases
from .full_residual_train import atomic_save, validation

TAG="matched_simple_control"
R=ROOT/"results"
STEPS=640
BATCH=5
VALIDATE=160
WIDTHS=(32,26)
DYNAMIC=8
INPUTS=62
ORDERED_VARIANT="decoderratetimingprefixmatched"
INDEPENDENT_VARIANT="decoderratetimingprefix"


class SimpleInfo(nn.Module):
    """The original three 3D convolutions with a wider input and matched parameter budget."""
    def __init__(self):
        super().__init__()
        a,b=WIDTHS
        self.net=nn.Sequential(nn.Conv3d(INPUTS,a,3,padding=1),nn.SiLU(),
                               nn.Conv3d(a,b,3,padding=1),nn.SiLU(),nn.Conv3d(b,2,3,padding=1))
        lead=torch.linspace(-1.,1.,20)
        self.register_buffer("lead",torch.stack((lead,lead.square()),0).view(1,2,20,1,1))
        self.to(memory_format=torch.channels_last_3d)

    def prepare(self,prefix):
        center=prefix.mean(2,keepdim=True)
        scale=(prefix-center).square().mean((1,2,3,4),keepdim=True).clamp_min(.005**2).sqrt()
        speed=prefix.square().mean((1,2,3,4),keepdim=True).clamp_min(.02**2).sqrt()
        return center,scale,speed,(prefix-center)/scale

    def first_layer(self,dynamic,static):
        conv=self.net[0]
        varying=F.conv3d(dynamic.contiguous(memory_format=torch.channels_last_3d),
                        conv.weight[:,:DYNAMIC],conv.bias,padding=1)
        kernel=conv.weight[:,DYNAMIC:]
        start,middle,end=(F.conv2d(static,kernel[:,:,phase].sum(2),padding=1)
                          for phase in (slice(1,None),slice(None),slice(None,2)))
        constant=torch.cat((start.unsqueeze(2),middle.unsqueeze(2).expand(-1,-1,dynamic.size(2)-2,-1,-1),
                            end.unsqueeze(2)),dim=2)
        return varying+constant

    def forward(self,ctx,history,raw,lead,decoder):
        center,scale,speed,prefix=ctx
        lead_planes=self.lead.expand(len(raw),-1,-1,raw.shape[-2],raw.shape[-1])
        dynamic=torch.cat((prefix,(history-center)/scale,(raw-center)/scale,lead_planes),dim=1)
        ones=torch.ones_like(center[:,:1,0])
        norm=decoder.square().mean((2,3),keepdim=True).clamp_min(1.e-8).rsqrt()
        static=torch.cat((center[:,:,0]/speed[:,:,0],ones*(scale[:,:,0]/.02).log(),
                          ones*(speed[:,:,0]/.2).log(),ones*(lead/(80+lead)),ones*float(lead==0),
                          decoder*norm),dim=1)
        full=self.first_layer(dynamic,static).contiguous(memory_format=torch.channels_last_3d)
        return self.net[1:](full)*scale

    def issue(self,native,ctx,history,lead):
        feature=[]

        def read(_,args):
            feature.append(args[0])

        hook=native.net.net.out.register_forward_pre_hook(read)
        try:
            raw=draw(native,history)
        finally:
            hook.remove()
        assert len(feature)==4 and feature[-1].shape==(len(history),48,32,64)
        correction=self(ctx,history,raw,lead,feature[-1])
        return raw,correction,torch.zeros_like(correction)


def paths(seed):
    name=f"{TAG}_{seed}"
    return ROOT/"weights"/f"{name}.pt",ROOT/"weights"/f"{name}_resume.pt",R/f"{name}_curve.csv"


def curriculum(ds,seed):
    rng=np.random.default_rng(seed)
    plan=[]
    for step in range(1,STEPS+1):
        frac=step/STEPS
        recent=0 if frac<=.12 else int(rng.integers(0,5 if frac<=.32 else 10))
        depth=1 if frac<=.32 else 2 if frac<=.77 else 3
        recent=min(recent,10-depth)
        plan.append((sample_cases(ds,rng,BATCH),recent,depth))
    return plan


def schedule_digest(plan):
    identities=[([(r["file"],r["start"],r["quarters"]) for r in rows],n,d) for rows,n,d in plan]
    return hashlib.sha256(json.dumps(identities).encode()).hexdigest()


def verify_reference(plan,seed,interaction,variant):
    selected=weights(32,interaction,"direct",seed,variant)
    resume=selected.with_name(selected.stem+"_resume.pt")
    if not resume.exists():
        return None
    main=torch.load(selected,map_location="cpu")
    ck=torch.load(resume,map_location="cpu")
    assert main["config"]==ck["config"]
    assert main["backbone_sha256"]==sha(CHECKPOINT)
    assert all(sha(ROOT/name)==checksum for name,checksum in main["code_sha256"].items())
    assert ck["step"]==STEPS and ck["config"]["batch"]==BATCH and ck["config"]["rate_mode"]=="timing"
    assert [(x["start_window"],x["unroll"]) for x in ck["progress"]]==[(n,d) for _,n,d in plan]
    assert sum(4*len(rows)*(n+d) for rows,n,d in plan)==ck["backbone_sample_calls"]
    assert ck["extra_label_calls"]==0
    return sha(selected)


def train(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    native=Native()
    model=SimpleInfo().cuda()
    params=sum(p.numel() for p in model.parameters())
    assert params==77496
    fit,dev=[Episodes("dipred",role) for role in ("fit","dev")]
    plan=curriculum(fit,seed)
    reference=verify_reference(plan,seed,"independent",INDEPENDENT_VARIANT)
    assert reference
    config=dict(seed=seed,steps=STEPS,batch=BATCH,rate_mode="timing",loss_units="prefix",parameters=params,
                source=sha(Path(__file__)),backbone=sha(CHECKPOINT),schedule=schedule_digest(plan),
                independent_reference=reference,source_files=[x["file"] for x in fit.rows])
    dev_cases=dev.cases(200,"dev")
    source_cases=[dict(r,start=0) for r in fit.rows]
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.0001)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00016)
    selected,resume,curvefile=paths(seed)
    start,best,elapsed,calls,curve,progress=0,np.inf,0.,0,[],[]
    if resume.exists():
        ck=torch.load(resume,map_location="cpu")
        assert ck["config"]==config
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        lr.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start,best,elapsed,calls,curve,progress=[ck[k] for k in ("step","best","seconds","calls","curve","progress")]
    tick=perf_counter()
    for step,(rows,recent,depth) in enumerate(plan[start:],start+1):
        data=load_measured(fit,rows,20*(recent+depth),"timing")
        h=data[:,:,:20].contiguous()
        ctx=model.prepare(h)
        with torch.no_grad():
            for j in range(recent):
                b,c,_=model.issue(native,ctx,h,20*j)
                h=(b+c).contiguous()
        opt.zero_grad(set_to_none=True)
        loss=0.
        for j in range(recent,recent+depth):
            b,c,_=model.issue(native,ctx,h,20*j)
            h=(b+c).contiguous()
            reference=data[:,:,20*(j+1):20*(j+2)]
            normalized_error=(h-reference)/ctx[1]
            loss+=normalized_error.square().mean()/depth
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        calls+=4*len(rows)*(recent+depth)
        progress.append(dict(step=step,start_window=recent,unroll=depth,loss=float(loss.detach()),grad=float(norm)))
        if step%VALIDATE==0:
            model.eval()
            val=validation(model,native,dev,dev_cases)
            source=validation(model,native,fit,source_cases)
            model.train()
            curve.append(dict(step=step,calls=calls,**{"dev_"+k:v for k,v in val.items()},
                              **{"train_"+k:v for k,v in source.items()}))
            if val["primary"]<best:
                best=val["primary"]
                atomic_save(dict(config=config,model=model.state_dict(),dev=val,step=step),selected)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
        if step%40==0:
            elapsed+=perf_counter()-tick
            atomic_save(dict(config=config,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=lr.state_dict(),
                step=step,best=best,seconds=elapsed,calls=calls,curve=curve,progress=progress,
                rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),resume)
            print(seed,step,calls,curve[-1] if step%VALIDATE==0 else progress[-1],flush=True)
            tick=perf_counter()


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    train(p.parse_args().seed)
