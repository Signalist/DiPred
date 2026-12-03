"""Train a continuous position branch alongside an unrestricted residual corrector."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import release
from .closure_deformation import TILES, coefficients, render, valid_area
from .conditional_window_corrector import STEPS, plan_for
from .data import Episodes, ROOT
from .full_residual_train import atomic_save, validation
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .multiscale_residual import trained as matched_simple
from .six_window_feedback import LEADS

TAG = "closure_deformation_learned"
R = ROOT/"results"
ARMS = ("geometry","shared","field")
LEARNERS = ARMS[:2]
WIDTH = 12


class ContinuousResidual(nn.Module):
    def __init__(self, core, arm):
        super().__init__()
        self.core = core
        self.arm = arm
        self.local = nn.Sequential(nn.Conv3d(8,WIDTH,3,padding=1),nn.SiLU(),
                                   nn.Conv3d(WIDTH,WIDTH,(3,1,1),padding=(1,0,0)),nn.SiLU(),
                                   nn.Conv3d(WIDTH,4,1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def prepare(self,prefix):
        context=self.core.prepare(prefix)
        center,scale=context[:2]
        return context,(prefix-center)/scale,valid_area(prefix)

    def produce(self,context,h,raw,a,b):
        ctx,initialized,support=context
        center,unit=ctx[:2]
        issued=raw+a+b
        features=torch.cat(((h-center)/unit,(raw-center)/unit,(a+b)/unit,initialized),dim=1)
        lattice=self.local(F.adaptive_avg_pool3d(features,TILES))
        kinds=("additive","amplitude") if self.arm=="field" else ("position","amplitude")
        tools=coefficients(lattice,issued,support,unit,kinds)
        if self.arm=="shared":
            tools["position"]=tools["position"].mean(2,keepdim=True).expand_as(tools["position"])
        return issued,tools

    def issue(self,native,context,h,t):
        raw,a,b=self.core.issue(native,context[0],h,t)
        p,tools=self.produce(context,h,raw,a,b)
        return raw,a,b+(render(p,tools)-p)


def paths(seed,arm):
    key=f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{key}.pt",ROOT/"weights"/f"{key}_resume.pt",R/f"{key}_curve.csv"


def build(native,seed,arm):
    core,parent,size=load(native,"independent",seed)
    if arm=="parent":
        return core,parent,size
    assert arm in ARMS
    return ContinuousResidual(core,arm).cuda(),parent,size


def train(native,source,dev,seed,arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model,parent,_=build(native,seed,arm)
    plan=plan_for(source,seed)
    config=dict(seed=seed,arm=arm,schedule=signature(plan),parent=parent,steps=STEPS,unroll=LEADS,tiles=TILES,
                params=sum(p.numel() for p in model.parameters()),code=sha(Path(__file__)),backbone=sha(CHECKPOINT),
                operators=sha(Path(__file__).with_name("closure_deformation.py")),extra_label_calls=0)
    opt=torch.optim.AdamW(model.parameters(),lr=.00055,weight_decay=1.e-5)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00003)
    best,resume,curve_path=paths(seed,arm)
    offset,calls,seconds,curve=0,0,0.,[]
    if resume.exists():
        state=torch.load(resume,map_location="cpu")
        assert config==state["config"]
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        offset,calls,seconds,curve=[state[k] for k in ("step","calls","seconds","curve")]
    cases=dev.cases(200,"dev")

    def test(step,stats):
        model.eval()
        score=validation(model,native,dev,cases)
        model.train()
        if not curve or score["primary"]<min(x["primary"] for x in curve):
            atomic_save(dict(config=config,step=step,model=model.state_dict(),metric=score),best)
        curve.append(dict(step=step,calls=calls,seconds=seconds,**score,**stats))
        print(seed,arm,step,score,stats,flush=True)

    model.train()
    if not curve:
        test(0,{})
    mark=perf_counter()
    train_stats=[]
    for step,(batch,burn) in enumerate(plan[offset:],offset+1):
        seq=source.load(batch,20*(burn+LEADS))
        h=seq[:,:,:20].contiguous()
        ctx=model.prepare(h)
        unit=ctx[0][1]
        with torch.no_grad():
            for j in range(burn):
                h,_=release(model,native,ctx,h,20*j)
        opt.zero_grad(set_to_none=True)
        terms=[]
        for j in range(burn,burn+LEADS):
            h,_=release(model,native,ctx,h,20*j)
            e=(h-seq[:,:,20*(j+1):20*(j+2)])/unit
            terms.append(e.square().mean())
        error=torch.stack(terms).mean()
        error.backward()
        head_gradient=model.local[-1].weight.grad.norm()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        calls+=4*len(batch)*(burn+LEADS)
        train_stats.append([float(error.detach()),float(terms[-1].detach()),float(head_gradient),float(g)])
        if step%80==0:
            seconds+=perf_counter()-mark
            test(step,dict(zip(("train_mse","train_last","head_gradient","norm"),np.mean(train_stats,axis=0))))
            atomic_save(dict(config=config,model=model.state_dict(),optimizer=opt.state_dict(),
                             scheduler=schedule.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                             step=step,calls=calls,seconds=seconds,curve=curve),resume)
            pd.DataFrame(curve).to_csv(curve_path,index=False)
            train_stats.clear()
            mark=perf_counter()


def model_for(native,seed,arm,last=False,tag=TAG):
    assert tag==TAG
    if arm=="simple":
        return matched_simple(native,seed,arm,last)
    model,parent,size=build(native,seed,arm)
    if arm=="parent":
        return model,dict(seed=seed,arm=arm,sha256=parent,size=size)
    path,final,_=paths(seed,arm)
    state=torch.load(final,map_location="cpu")
    if last:
        path=final
    ck=state if last else torch.load(path,map_location="cpu")
    conf=state["config"]
    assert conf==ck["config"] and conf["parent"]==parent and state["step"]==STEPS
    assert conf["backbone"]==sha(CHECKPOINT) and conf["code"]==sha(Path(__file__))
    assert conf["operators"]==sha(Path(__file__).with_name("closure_deformation.py"))
    if not last:
        assert ck["step"]==min(state["curve"],key=lambda d:d["primary"])["step"]
    model.load_state_dict(ck["model"])
    return model.eval(),dict(seed=seed,arm=arm,steps=STEPS,selected=ck["step"],size=path.stat().st_size,
                             sha256=sha(path),calls=state["calls"],exposures=0,seconds=state["seconds"],
                             schedule=conf["schedule"],parameters=conf["params"])


def audit(native,source,seed):
    case=source.cases(40,"fit",seed)[0]
    truth=source.load([case],40)
    initial=truth[:,:,:20].contiguous()
    model_for_context,_,_=build(native,seed,"parent")
    with torch.no_grad():
        expected,_=release(model_for_context,native,model_for_context.prepare(initial),initial,0)
    rows=[]
    for arm in ARMS:
        model,_,_=build(native,seed,arm)
        ctx=model.prepare(initial)
        stages=[]

        def tap(_,args):
            if len(stages)%4==0:
                assert args[0].count_nonzero()==0
            stages.append(int(args[1][0]))

        hook=native.net.net.register_forward_pre_hook(tap)
        try:
            p,_=release(model,native,ctx,initial,0)
            torch.testing.assert_close(p,expected,rtol=0,atol=0)
            q,_=release(model,native,ctx,p,20)
            loss=((q-truth[:,:,40:60])/ctx[0][1]).square().mean()
            gradients=torch.autograd.grad(loss,(p,model.local[-1].weight))
        finally:
            hook.remove()
        assert stages==[99,66,33,0]*2
        for g in gradients:
            assert g.isfinite().all() and g.norm()>0
        rows.append(dict(arm=arm,source=case["file"],start=case["start"],initial_identity=True,trace=stages,
                         history_gradient=float(gradients[0].norm()),head_gradient=float(gradients[1].norm())))
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(rows,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("audit","train"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    p.add_argument("--arms",choices=ARMS,nargs="+",default=ARMS)
    a=p.parse_args()
    native=Native()
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev") if a.task=="train" else None
    for seed in a.seeds:
        if a.task=="audit":
            audit(native,source,seed)
        else:
            for arm in a.arms:
                train(native,source,dev,seed,arm)
