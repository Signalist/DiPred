"""Coordinate the mean and frame-dependent parts of the released velocity residual."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import paths as reference
from .boundary_supervision import release
from .conditional_window_corrector import signed_changes
from .data import ROOT, Episodes
from .full_residual_train import atomic_save, validation
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .six_window_feedback import LEADS, STEPS, training_plan

TAG = "output_residual_coordination"
R = ROOT/"results"
ARMS = ("coupled","separate","reversed")
WIDTH = 8
CORRECTOR_LR = .0004
COORDINATION_LR = .0016


def standardize(field,limit):
    dims = tuple(range(2,field.ndim))
    rms = field.square().mean(dims,keepdim=True).maximum(limit.square()).sqrt()
    return (field/rms).tanh()


def decoder():
    head = nn.Sequential(nn.Conv2d(8,WIDTH,3,padding=1,bias=False),nn.SiLU(),
                         nn.Conv2d(WIDTH,2,1,bias=False))
    nn.init.zeros_(head[-1].weight)
    return head


def read(head,fields):
    b,c,t,y,x = fields.shape
    channels = fields.transpose(1,2).reshape(b*t,c,y,x)
    return head(channels).unflatten(0,(b,t)).transpose(1,2)


class OutputCoordination(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm = arm
        self.mean = decoder()
        self.wave = decoder()

    def signals(self,raw,delta,issued,history,context):
        center,units = context[:2]
        mean = delta.mean(2,keepdim=True)
        wave = delta-mean
        slope = signed_changes(issued.transpose(1,2)).transpose(1,2)
        change = signed_changes(wave.transpose(1,2)).transpose(1,2)
        local_rate = standardize(slope,.1*units)
        relative_mean = standardize(mean,.1*units)
        relative_wave = standardize(wave,.1*units)
        if self.arm=="separate":
            mean_message = relative_mean
            wave_message = local_rate
        else:
            paired_rate = local_rate.flip(2) if self.arm=="reversed" else local_rate
            mean_message = (relative_wave*paired_rate).mean(2,keepdim=True)
            wave_message = relative_mean*paired_rate
        mean_features = torch.cat((mean/units,((raw-center)/units).mean(2,keepdim=True),
                                   ((history-center)/units).mean(2,keepdim=True),mean_message),dim=1)
        wave_features = torch.cat((wave/units,standardize(change,.1*units),local_rate,wave_message),dim=1)
        return mean_features,wave_features

    def forward(self,raw,delta,issued,history,context):
        mean,wave = self.signals(raw,delta,issued,history,context)
        dm,dw = read(self.mean,mean),read(self.wave,wave)
        return dm*context[1],(dw-dw.mean(2,keepdim=True))*context[1]


class CoordinatedCorrector(nn.Module):
    def __init__(self,core,arm):
        super().__init__()
        self.core = core
        self.output = OutputCoordination(arm).cuda()

    def prepare(self,prefix):
        return self.core.prepare(prefix)

    def issue(self,native,ctx,h,t):
        b,a,c = self.core.issue(native,ctx,h,t)
        original = b+a+c
        mean,wave = self.output(b,a+c,original,h,ctx)
        return b,a,c+(mean+wave)


def init(native,seed,arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model,parent,_ = load(native,"independent",seed)
    return CoordinatedCorrector(model,arm).eval(),parent


def paths(seed,arm):
    stem = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt",ROOT/"weights"/f"{stem}_resume.pt",R/f"{stem}_curve.csv"


def fit(native,source,dev,seed,arm):
    model,parent = init(native,seed,arm)
    plan = training_plan(source,seed)
    cfg = dict(seed=seed,arm=arm,parent=parent,schedule=signature(plan),steps=STEPS,unroll=LEADS,width=WIDTH,
               backbone=sha(CHECKPOINT),code=sha(Path(__file__)),core_lr=CORRECTOR_LR,output_lr=COORDINATION_LR,
               parameters=sum(p.numel() for p in model.parameters()))
    matched = torch.load(reference("field",seed)[1],map_location="cpu")
    assert cfg["parent"]==matched["config"]["parent"] and cfg["schedule"]==matched["config"]["schedule"]
    groups = ({"params":model.core.parameters(),"lr":CORRECTOR_LR},
              {"params":model.output.parameters(),"lr":COORDINATION_LR})
    optimizer = torch.optim.AdamW(groups,weight_decay=1.e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00003)
    best,resume,curve_path = paths(seed,arm)
    offset,calls,elapsed,curve = 0,0,0.,[]
    if resume.exists():
        saved = torch.load(resume,map_location="cpu")
        assert saved["config"]==cfg
        offset,calls,elapsed,curve = [saved[k] for k in ("step","calls","seconds","curve")]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    cases = dev.cases(200,"dev")

    def record(step,stats):
        model.eval()
        report = validation(model,native,dev,cases)
        model.train()
        if not curve or report["primary"]<min(q["primary"] for q in curve):
            atomic_save(dict(config=cfg,model=model.state_dict(),step=step,metric=report),best)
        curve.append(dict(step=step,calls=calls,seconds=elapsed,**report,**stats))
        print(seed,arm,step,report,flush=True)

    model.train()
    if offset==0:
        record(0,{})
    timer = perf_counter()
    losses = []
    for step,(rows,burn) in enumerate(plan[offset:],offset+1):
        truth = source.load(rows,20*(burn+LEADS))
        h = truth[:,:,:20].contiguous()
        ctx = model.prepare(h)
        with torch.no_grad():
            for j in range(burn):
                h,_ = release(model,native,ctx,h,20*j)
        optimizer.zero_grad(set_to_none=True)
        loss = ctx[1].new_zeros(())
        for j in range(burn,burn+LEADS):
            h,_ = release(model,native,ctx,h,20*j)
            e = (h-truth[:,:,20*(j+1):20*(j+2)])/ctx[1]
            loss = loss+e.square().mean()/LEADS
        loss.backward()
        head = model.output.mean[-1].weight.grad.norm()+model.output.wave[-1].weight.grad.norm()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls += 4*len(rows)*(burn+LEADS)
        losses.append((loss.item(),grad.item(),head.item()))
        if step % 80==0:
            elapsed += perf_counter()-timer
            a,b,c = np.mean(losses,axis=0)
            record(step,dict(train_field=a,grad=b,output_grad=c))
            atomic_save(dict(config=cfg,step=step,calls=calls,seconds=elapsed,curve=curve,
                             model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),resume)
            pd.DataFrame(curve).to_csv(curve_path,index=False)
            timer = perf_counter()
            losses.clear()
    assert calls==matched["calls"]


def trained(native,seed,arm,final=False):
    checkpoint,resume,_ = paths(seed,arm)
    state,selected = [torch.load(p,map_location="cpu") for p in (resume,checkpoint)]
    model,parent = init(native,seed,arm)
    assert selected["config"]==state["config"] and state["step"]==STEPS
    assert selected["config"]["parent"]==parent
    assert selected["step"]==min(state["curve"],key=lambda v:v["primary"])["step"]
    if final:
        model.load_state_dict(state["model"])
        p = resume
    else:
        model.load_state_dict(selected["model"])
        p = checkpoint
    return model.eval(),dict(seed=seed,arm=arm,selected=selected["step"],steps=state["step"],
                             calls=state["calls"],seconds=state["seconds"],parameters=state["config"]["parameters"],
                             schedule=state["config"]["schedule"],sha256=sha(p),size=p.stat().st_size)


def audit(native,source,seed):
    row = source.cases(40,"fit",seed)[0]
    seq = source.load([row],40)
    h = seq[:,:,:20].contiguous()
    parent,_,_ = load(native,"independent",seed)
    with torch.no_grad():
        base,_=release(parent,native,parent.prepare(h),h,0)
    scores=[]
    for arm in ARMS:
        net,_ = init(native,seed,arm)
        ctx=net.prepare(h)
        labels,outputs=[],[]
        backbone=native.net.net
        def check(_,args):
            if len(labels)%4==0:
                assert args[0].count_nonzero()==0
            labels.append(int(args[1][0]))
        def capture(_,inputs,result):
            outputs.extend(result)
        token=backbone.register_forward_pre_hook(check)
        handle=net.output.register_forward_hook(capture)
        try:
            try:
                first,_=release(net,native,ctx,h,0)
            finally:
                handle.remove()
            assert torch.equal(first,base)
            second,_=release(net,native,ctx,first,20)
            loss=(second-seq[:,:,40:60]).square().mean()
            state,mean,wave=torch.autograd.grad(loss,(first,*outputs))
        finally:
            token.remove()
        assert labels==[99,66,33,0]*2 and all(v.isfinite().all() and v.norm()>0 for v in (state,mean,wave))
        scores.append(dict(arm=arm,labels=labels,first_release_gradient=float(state.norm()),
                           first_mean_gradient=float(mean.norm()),first_wave_gradient=float(wave.norm())))
    assert all(not p.requires_grad for p in native.net.parameters())
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(dict(seed=seed,file=row["file"],arms=scores),indent=2)+"\n")
    print(scores,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("train","audit"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a=p.parse_args()
    native=Native()
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev") if a.task=="train" else None
    for seed in a.seeds:
        if a.task=="audit":
            audit(native,source,seed)
        else:
            for arm in a.arms:
                fit(native,source,dev,seed,arm)
