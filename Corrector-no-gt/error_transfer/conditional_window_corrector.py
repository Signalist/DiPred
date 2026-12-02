"""Learn jointly conditioned block means and signed, frame-specific residual structure."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import release
from .data import ROOT, Episodes
from .full_residual_train import atomic_save, validation
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .six_window_feedback import LEADS, training_plan

TAG = "conditional_window_corrector"
R = ROOT/"results"
ARMS = ("coupled","separate","reversed","framewise","simple")
ALTS = ARMS[:-1]
WIDTH = 8
STEPS = 240
LAG = 4


def project(layer, x):
    n,t = x.shape[:2]
    return layer(x.flatten(0,1)).unflatten(0,(n,t))


def signed_changes(x):
    t = torch.arange(x.shape[1],device=x.device)
    return .5*(x.index_select(1,(t+LAG).clamp_max(x.shape[1]-1))-x.index_select(1,(t-LAG).clamp_min(0)))


class WindowExchange(nn.Module):
    """A low-cost exchange at the latent grid before the existing full-field decoder."""
    def __init__(self,block,channels,arm):
        super().__init__()
        self.block = block
        self.arm = arm
        self.mean_input = nn.Conv2d(channels,WIDTH,1,bias=False)
        self.wave_input = nn.Conv2d(channels,WIDTH,1,bias=False)
        self.rate_input = nn.Conv2d(channels,WIDTH,1,bias=False)
        self.mean_output = nn.Conv2d(WIDTH,channels,1,bias=False)
        self.wave_output = nn.Conv2d(WIDTH,channels,1,bias=False)
        nn.init.zeros_(self.mean_output.weight)
        nn.init.zeros_(self.wave_output.weight)

    def signals(self, field):
        if self.arm=="framewise":
            mean = project(self.mean_input,field)
            wave = project(self.wave_input,field)
            rate = project(self.rate_input,field.roll(LAG,2)-field.roll(-LAG,2))
            return mean, wave+rate
        anchor = field.mean(1,keepdim=True)
        mean = project(self.mean_input,anchor)
        wave = project(self.wave_input,field-anchor)
        rate = project(self.rate_input,signed_changes(field))
        if self.arm=="separate":
            dynamic = wave+rate
        else:
            # Only the messages that exchange information between the mean and the wave
            # see a reversed lead in the matched control. The direct wave path is shared.
            message = rate.flip(1) if self.arm=="reversed" else rate
            forward = mean.tanh()*message
            backward = (wave.tanh()*message.tanh()).mean(1,keepdim=True)
            mean = mean+backward
            dynamic = wave+rate+forward
        return mean, dynamic-dynamic.mean(1,keepdim=True)

    def forward(self,z,n):
        local = self.block(z,n)
        mean, wave = self.signals(local.unflatten(0,(n,20)))
        update = project(self.mean_output,mean)+project(self.wave_output,wave)
        return local+update.flatten(0,1)


def init(native,arm,seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model,parent,_ = load(native,"matched_simple" if arm=="simple" else "independent",seed)
    if arm in ALTS:
        model.blocks[-1] = WindowExchange(model.blocks[-1],model.width,arm).cuda()
    elif arm not in ("simple","parent"):
        raise ValueError(arm)
    return model,parent


def plan_for(source,seed):
    plan = training_plan(source,seed)+training_plan(source,seed+21829)
    assert len(plan)>=STEPS
    return plan[:STEPS]


def paths(seed,arm):
    stem = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt",ROOT/"weights"/f"{stem}_resume.pt",R/f"{stem}_curve.csv"


def train(native,source,dev,seed,arm):
    model,parent = init(native,arm,seed)
    plan = plan_for(source,seed)
    cfg = dict(arm=arm,seed=seed,parent=parent,steps=STEPS,unroll=LEADS,schedule=signature(plan),
               parameters=sum(p.numel() for p in model.parameters()),width=WIDTH,lag=LAG,
               backbone=sha(CHECKPOINT),code=sha(Path(__file__)))
    best,resume,curve_file = paths(seed,arm)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.00055,weight_decay=1.e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00003)
    offset,calls,elapsed,curve = 0,0,0.,[]
    if resume.exists():
        ck = torch.load(resume,map_location="cpu")
        assert ck["config"]==cfg
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
        offset,calls,elapsed,curve = (ck[k] for k in ("step","calls","seconds","curve"))
    cases = dev.cases(200,"dev")

    def record(step,stats):
        model.eval()
        val = validation(model,native,dev,cases)
        model.train()
        if not curve or val["primary"]<min(c["primary"] for c in curve):
            atomic_save(dict(config=cfg,model=model.state_dict(),step=step,metric=val),best)
        curve.append(dict(step=step,calls=calls,seconds=elapsed,**val,**stats))
        print(seed,arm,step,val,flush=True)

    model.train()
    if offset==0:
        record(0,{})
    start = perf_counter()
    statistics = []
    for step,(batch,burn) in enumerate(plan[offset:],offset+1):
        truth = source.load(batch,20*(burn+LEADS))
        h = truth[:,:,:20].contiguous()
        ctx = model.prepare(h)
        with torch.no_grad():
            for j in range(burn):
                h,_ = release(model,native,ctx,h,20*j)

        optimizer.zero_grad(set_to_none=True)
        loss = ctx[1].new_zeros(())
        for j in range(burn,burn+LEADS):
            h,_ = release(model,native,ctx,h,20*j)
            loss = loss+((h-truth[:,:,20*(j+1):20*(j+2)])/ctx[1]).square().mean()/LEADS
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls += 4*len(batch)*(burn+LEADS)
        statistics.append((loss.item(),gradient.item()))
        if step%80==0:
            elapsed += perf_counter()-start
            value,grad=np.mean(statistics,axis=0)
            record(step,dict(train_field=value,grad=grad))
            atomic_save(dict(config=cfg,model=model.state_dict(),optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all(),step=step,calls=calls,
                             seconds=elapsed,curve=curve),resume)
            pd.DataFrame(curve).to_csv(curve_file,index=False)
            statistics.clear()
            start = perf_counter()


def trained(native,arm,seed):
    p,resume,_ = paths(seed,arm)
    ck,state = [torch.load(path,map_location="cpu") for path in (p,resume)]
    model,parent = init(native,arm,seed)
    assert ck["config"]==state["config"] and state["step"]==STEPS
    assert ck["config"]["parent"]==parent and ck["config"]["backbone"]==sha(CHECKPOINT)
    assert ck["step"]==min(state["curve"],key=lambda r:r["primary"])["step"]
    model.load_state_dict(ck["model"])
    manifest = dict(seed=seed,arm=arm,selected=ck["step"],steps=state["step"],sample_calls=state["calls"],
                    parameters=state["config"]["parameters"],time_seconds=state["seconds"],
                    schedule=state["config"]["schedule"],weight_sha256=sha(p))
    return model.eval(),manifest


def audit(native,source,seed):
    case = source.cases(40,"fit",seed)[0]
    truth = source.load([case],40)
    history = truth[:,:,:20].contiguous()
    plain,_ = init(native,"parent",seed)
    with torch.no_grad():
        expected,_ = release(plain,native,plain.prepare(history),history,0)
    report = []
    for arm in ALTS:
        net,_ = init(native,arm,seed)
        ctx = net.prepare(history)
        with torch.no_grad():
            parent,_ = release(net,native,ctx,history,0)
        assert torch.equal(parent,expected)
        state = parent.detach().requires_grad_(True)
        labels = []
        def watch(_,args):
            if not labels:
                assert args[0].count_nonzero()==0
            labels.append(int(args[1][0]))
        hook = native.net.net.register_forward_pre_hook(watch)
        try:
            child,_ = release(net,native,ctx,state,20)
            target = truth[:,:,40:60]
            loss = (child-target).square().mean()
            out = net.blocks[-1]
            gradients = torch.autograd.grad(loss,(state,out.mean_output.weight,out.wave_output.weight))
        finally:
            hook.remove()
        assert labels==[99,66,33,0] and all(g.isfinite().all() and g.norm()>0 for g in gradients)
        report.append(dict(arm=arm,labels=labels,identical_start=True,
                           state_gradient=float(gradients[0].norm()),
                           mean_param_gradient=float(gradients[1].norm()),
                           wave_param_gradient=float(gradients[2].norm())))
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(dict(seed=seed,file=case["file"],arms=report),indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("train","audit"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a = p.parse_args()
    native = Native()
    source = Episodes("dipred","fit")
    dev = Episodes("dipred","dev") if a.task=="train" else None
    for seed in a.seeds:
        if a.task=="audit":
            audit(native,source,seed)
        else:
            for arm in a.arms:
                train(native,source,dev,seed,arm)
