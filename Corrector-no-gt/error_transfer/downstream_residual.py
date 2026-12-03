"""Separate present-field supervision from downstream supervision of a full output branch."""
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
from .conditional_window_corrector import STEPS, plan_for
from .data import Episodes, ROOT
from .full_residual_train import atomic_save, validation
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .multiscale_residual import trained as matched_simple
from .six_window_feedback import LEADS

TAG="downstream_residual"
R=ROOT/"results"
ARMS=("future","reversed","joint","field")
LEARNERS=ARMS[:-1]
WIDTH=15


class FoldedFrameBlock(nn.Module):
    """Absorb the two fixed within-frame channel permutations into one linear map."""
    def __init__(self,block):
        super().__init__()
        assert block.interaction=="independent"
        self.spatial=block.spatial
        width=self.spatial.out_channels
        self.merge=nn.Conv2d(width,width,1).to(block.combine.weight)
        left,base,right=block.combine.weight.detach().chunk(3,dim=1)
        with torch.no_grad():
            self.merge.weight.copy_(left.roll(-block.lag,dims=1)+base+right.roll(block.lag,dims=1))
            self.merge.bias.copy_(block.combine.bias)

    def forward(self,z,batch):
        return z+self.merge(F.silu(self.spatial(z)))


class DownstreamResidual(nn.Module):
    """Produce an unrestricted velocity field and a separately supervised second field."""
    def __init__(self,core):
        super().__init__()
        core.blocks=nn.ModuleList(FoldedFrameBlock(block) for block in core.blocks)
        self.core=core
        self.read=nn.Sequential(nn.Conv3d(8,WIDTH,3,stride=(1,2,2),padding=1),nn.SiLU(),
                                 nn.Conv3d(WIDTH,WIDTH,(3,1,1),padding=(1,0,0)),nn.SiLU(),
                                 nn.Conv3d(WIDTH,8,1))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def prepare(self,prefix):
        context=self.core.prepare(prefix)
        center,unit=context[:2]
        return context,(prefix-center)/unit

    def components(self,native,context,history,t):
        ctx,prefix=context
        raw,a,b=self.core.issue(native,ctx,history,t)
        center,unit=ctx[:2]
        z=torch.cat(((history-center)/unit,(raw-center)/unit,(a+b)/unit,prefix),dim=1)
        fields=self.read(z.contiguous(memory_format=torch.channels_last_3d))
        # Predict the four spatial subcells at every physical frame. The second
        # field can modify any of the 20 x 32 x 64 outputs.
        dense=F.pixel_shuffle(fields.transpose(1,2).flatten(0,1),2).unflatten(0,(len(raw),20)).transpose(1,2)
        return raw,a,b,dense*unit

    def issue(self,native,context,history,t):
        raw,a,b,extra=self.components(native,context,history,t)
        return raw,a,b+extra


def routes(raw,a,b,extra,arm):
    """Keep the same physical release for every optimization rule."""
    now=extra.detach() if arm in ("future","reversed") else extra
    if arm=="reversed":
        flip=extra.flip(2)
        carried=extra.detach()+(flip-flip.detach())
    elif arm=="field":
        carried=extra.detach()
    else:
        carried=extra
    return (raw+a+(b+now)).contiguous(),(raw+a+(b+carried)).contiguous()


def paths(seed,arm):
    stem=f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt",ROOT/"weights"/f"{stem}_resume.pt",R/f"{stem}_curve.csv"


def build(native,seed,arm):
    core,parent,size=load(native,"independent",seed)
    if arm=="parent":
        return core,parent,size
    assert arm in ARMS
    return DownstreamResidual(core).cuda(),parent,size


def fit(native,source,dev,seed,arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model,parent,_=build(native,seed,arm)
    plan=plan_for(source,seed)
    config=dict(arm=arm,seed=seed,parent=parent,schedule=signature(plan),steps=STEPS,unroll=LEADS,
                parameters=sum(x.numel() for x in model.parameters()),width=WIDTH,
                code=sha(Path(__file__)),backbone=sha(CHECKPOINT),extra_label_calls=0)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00055,weight_decay=1.e-5)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00003)
    best,last,csv=paths(seed,arm)
    offset,calls,seconds,curve=0,0,0.,[]
    if last.is_file():
        saved=torch.load(last,map_location="cpu")
        assert saved["config"]==config
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        offset,calls,seconds,curve=(saved[k] for k in ("step","calls","seconds","curve"))
    cases=dev.cases(200,"dev")

    def evaluate(step,stats):
        model.eval()
        val=validation(model,native,dev,cases)
        model.train()
        if not curve or val["primary"]<min(row["primary"] for row in curve):
            atomic_save(dict(config=config,step=step,metric=val,model=model.state_dict()),best)
        curve.append(dict(step=step,calls=calls,seconds=seconds,**val,**stats))
        print(seed,arm,step,val,stats,flush=True)

    model.train()
    if not curve:
        evaluate(0,{})
    start=perf_counter()
    samples=[]
    for step,(batch,burn) in enumerate(plan[offset:],offset+1):
        truth=source.load(batch,20*(burn+LEADS))
        h=truth[:,:,:20].contiguous()
        ctx=model.prepare(h)
        unit=ctx[0][1]
        with torch.no_grad():
            for j in range(burn):
                h,_=release(model,native,ctx,h,20*j)
        optimizer.zero_grad(set_to_none=True)
        terms=[]
        corrections=[]
        for j in range(burn,burn+LEADS):
            raw,a,b,delta=model.components(native,ctx,h,20*j)
            prediction,h=routes(raw,a,b,delta,arm)
            target=truth[:,:,20*(j+1):20*(j+2)]
            terms.append(((prediction-target)/unit).square().mean())
            corrections.append((delta.detach()/unit).square().mean())
        loss=torch.stack(terms).mean()
        loss.backward()
        outlet=model.read[-1].weight.grad.norm()
        gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls+=4*len(batch)*(burn+LEADS)
        samples.append([loss.detach().item(),terms[-1].detach().item(),
                        torch.stack(corrections).mean().sqrt().item(),outlet.item(),gradient.item()])
        if step%80==0:
            seconds+=perf_counter()-start
            values=np.mean(samples,axis=0)
            evaluate(step,dict(zip(("train_loss","train_last","branch_rms","branch_gradient","gradient"),values)))
            atomic_save(dict(config=config,model=model.state_dict(),optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all(),step=step,calls=calls,seconds=seconds,
                             curve=curve),last)
            pd.DataFrame(curve).to_csv(csv,index=False)
            start=perf_counter()
            samples.clear()


def model_for(native,seed,arm,last=False,tag=TAG):
    assert tag==TAG
    if arm=="simple":
        return matched_simple(native,seed,arm,last)
    model,parent,size=build(native,seed,arm)
    if arm=="parent":
        return model,dict(seed=seed,arm=arm,sha256=parent,size=size)
    best,end,_=paths(seed,arm)
    state=torch.load(end,map_location="cpu")
    path=end if last else best
    chosen=state if last else torch.load(path,map_location="cpu")
    cfg=state["config"]
    assert cfg==chosen["config"] and cfg["parent"]==parent and state["step"]==STEPS
    assert cfg["backbone"]==sha(CHECKPOINT) and cfg["code"]==sha(Path(__file__))
    if not last:
        assert chosen["step"]==min(state["curve"],key=lambda row:row["primary"])["step"]
    model.load_state_dict(chosen["model"])
    return model.eval(),dict(seed=seed,arm=arm,size=path.stat().st_size,sha256=sha(path),steps=STEPS,
                             selected=chosen["step"],calls=state["calls"],exposures=0,seconds=state["seconds"],
                             schedule=cfg["schedule"],parameters=cfg["parameters"])


def audit(native,source,seed):
    case=source.cases(40,"fit",seed)[0]
    seq=source.load([case],40)
    initial=seq[:,:,:20].contiguous()
    base,_,_=build(native,seed,"parent")
    model,_,_=build(native,seed,"future")
    ctx=model.prepare(initial)
    with torch.no_grad():
        expected,_=release(base,native,base.prepare(initial),initial,0)
        start,_=release(model,native,ctx,initial,0)
        torch.testing.assert_close(start,expected,atol=2.e-7,rtol=2.e-6)
        initial_difference=float((start-expected).abs().max())
        # Audit the exact routing on nonzero corrections as well as at identity.
        model.read[-1].weight.fill_(.003)
        model.read[-1].bias.fill_(.001)
    assert not any(p.requires_grad for p in native.net.parameters())
    reference=None
    previous=None
    physical=None
    findings=[]
    for arm in ("joint","future","reversed","field"):
        stages=[]
        def observe(_,args):
            if len(stages)%4==0:
                assert args[0].count_nonzero()==0
            stages.append(int(args[1][0]))
        hook=native.net.net.register_forward_pre_hook(observe)
        try:
            raw,a,b,extra=model.components(native,ctx,initial,0)
            current,h=routes(raw,a,b,extra,arm)
            torch.testing.assert_close(current,h,atol=0,rtol=0)
            live=((current-seq[:,:,20:40])/ctx[0][1]).square().mean()
            g,=torch.autograd.grad(live,extra,allow_unused=True,retain_graph=True)
            p,_=release(model,native,ctx,h,20)
            later=((p-seq[:,:,40:60])/ctx[0][1]).square().mean()
            gradient_h,=torch.autograd.grad(later,h)
            future,=torch.autograd.grad(h,extra,grad_outputs=gradient_h,allow_unused=True)
        finally:
            hook.remove()
        if reference is None:
            reference=gradient_h
            previous=current.detach()
            physical=p.detach()
        torch.testing.assert_close(previous,current,atol=0,rtol=0)
        torch.testing.assert_close(physical,p,atol=0,rtol=0)
        assert stages==[99,66,33,0]*2
        assert (reference-gradient_h).norm()<=reference.norm()*1.e-5
        if arm in ("future","reversed"):
            assert g is None
            proposal=gradient_h.flip(2) if arm=="reversed" else gradient_h
            torch.testing.assert_close(future,proposal,atol=0,rtol=0)
        elif arm=="field":
            assert g.norm()>0 and future is None
        else:
            assert g.norm()>0 and future.norm()>0
        findings.append(dict(arm=arm,trace=stages,initial_max_difference=initial_difference,nonzero_equal_release=True,
                            frame_flip_matches=arm=="reversed",current=0. if g is None else float(g.norm()),
                            future=0. if future is None else float(future.norm())))
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(findings,indent=2)+"\n")
    print(findings,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("audit","train"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args=p.parse_args()
    native=Native()
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev") if args.task=="train" else None
    for seed in args.seeds:
        if args.task=="audit":
            audit(native,source,seed)
        else:
            for arm in args.arms:
                fit(native,source,dev,seed,arm)
