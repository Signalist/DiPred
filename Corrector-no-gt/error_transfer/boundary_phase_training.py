"""Use the same physical increments as both within-window and cross-window supervision."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import release
from .data import ROOT, Episodes
from .full_residual_train import atomic_save, validation
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .origin_pair_training import (CALIBRATION_BATCHES, NEAR, STEPS, origins,
                                   trained as previous)
from .six_window_feedback import LEADS

TAG="boundary_phase_training"
R=ROOT/"results"
MODES=("aligned","reversed","boundary")
SPAN=4
FRAMES=20
GRADIENT_FRACTION=.20
EARLY=[0,2]
LATE=[1,3]


def edge_samples(old,new,offset):
    """Align each phase's window join with the other phase's interior."""
    assert SPAN<=offset<=FRAMES-SPAN
    split_before=torch.stack((old[EARLY,:,-SPAN:],old[LATE,:,-SPAN:]),dim=1)
    split_after=torch.stack((new[EARLY,:,:SPAN],new[LATE,:,:SPAN]),dim=1)
    pos=FRAMES-offset
    internal_before=torch.stack((old[LATE,:,pos-SPAN:pos],new[EARLY,:,offset-SPAN:offset]),dim=1)
    internal_after=torch.stack((old[LATE,:,pos:pos+SPAN],new[EARLY,:,offset:offset+SPAN]),dim=1)
    return split_before,split_after,internal_before,internal_after


def assert_physics(old,new,offset):
    before,after,view_before,view_after=edge_samples(old,new,offset)
    assert torch.equal(before,view_before) and torch.equal(after,view_after)


def increments(old,new,unit,offset):
    a,b,c,d=edge_samples(old,new,offset)
    common=(.5*(unit[EARLY].square()+unit[LATE].square())).sqrt().unsqueeze(1)
    return (b-a)/common,(d-c)/common


def penalties(edge,inside):
    return dict(aligned=(.5*(edge-inside)).square().mean(),
                reversed=(.5*(edge-inside.flip(3))).square().mean(),
                boundary=.5*(edge.square().mean()+inside.square().mean()))


def release_gradient_powers(old,new,unit):
    """Calibrate relative gradients at the two physical releases on source data."""
    with torch.inference_mode(False),torch.enable_grad():
        pred=[x.clone().requires_grad_(True) for x in (old,new)]
        unit=unit.clone()
        own=.5*sum((p/unit).square().mean() for p in pred)
        losses={"field":own,**penalties(*increments(*pred,unit,NEAR))}
        result={}
        for name,value in losses.items():
            gradient=torch.autograd.grad(value,pred,retain_graph=name!="boundary")
            result[name]=sum(g.square().sum().item() for g in gradient)
    return result


def paths(seed,arm):
    key=f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{key}.pt",ROOT/"weights"/f"{key}_resume.pt",R/f"{key}_curve.csv"


def calibration_path(seed):
    return R/f"{TAG}_{seed}_calibration.json"


@torch.inference_mode()
def calibrate(native,source,seed,plan):
    model,parent,_=load(native,"independent",seed)
    losses={k:[] for k in ("field",*MODES)}
    powers={k:[] for k in losses}
    calls=0
    for rows,burn in plan[:CALIBRATION_BATCHES]:
        seq=source.load(rows,FRAMES*(burn+LEADS))
        h=seq[:,:,:FRAMES].contiguous()
        ctx=model.prepare(h)
        residual=None
        previous_target=None
        for j in range(burn+LEADS):
            h,_=release(model,native,ctx,h,j*FRAMES)
            if j>=burn:
                target=seq[:,:,FRAMES*(j+1):FRAMES*(j+2)]
                error=h-target
                losses["field"].append((error/ctx[1]).square().mean().item())
                if residual is not None:
                    assert_physics(previous_target,target,NEAR)
                    terms=penalties(*increments(residual,error,ctx[1],NEAR))
                    for arm,value in terms.items():
                        losses[arm].append(value.item())
                    for arm,energy in release_gradient_powers(residual,error,ctx[1]).items():
                        powers[arm].append(energy)
                residual=error
                previous_target=target
        calls+=4*len(rows)*(burn+LEADS)
    means={k:float(np.mean(v)) for k,v in losses.items()}
    energies={k:float(np.mean(v)) for k,v in powers.items()}
    assert all(np.isfinite(v) and v>0 for v in (*means.values(),*energies.values()))
    write=dict(seed=seed,parent=parent,schedule=signature(plan[:CALIBRATION_BATCHES]),role="fit",
               batches=CALIBRATION_BATCHES,extra_calls=calls,means=means,gradient_msq=energies,
               target_gradient_fraction=GRADIENT_FRACTION,
               weight={arm:GRADIENT_FRACTION*np.sqrt(energies["field"]/energies[arm]) for arm in MODES})
    calibration_path(seed).write_text(json.dumps(write,indent=2)+"\n")
    print(write,flush=True)
    return write


def train(native,source,dev,seed,arm,plan,scale):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model,parent,_=load(native,"independent",seed)
    config=dict(seed=seed,arm=arm,parent=parent,steps=STEPS,unroll=LEADS,near=NEAR,span=SPAN,
                schedule=signature(plan),calibration=sha(calibration_path(seed)),
                weight=scale["weight"][arm],backbone=sha(CHECKPOINT),code=sha(Path(__file__)),
                parameters=sum(p.numel() for p in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=1.e-5)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00003)
    best,resume,table=paths(seed,arm)
    offset,calls,seconds,curve=0,0,0.,[]
    if resume.is_file():
        state=torch.load(resume,map_location="cpu")
        assert state["config"]==config
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        lr.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        offset,calls,seconds,curve=[state[k] for k in ("step","calls","seconds","curve")]
    cases=dev.cases(200,"dev")

    def evaluate(step,stats):
        model.eval()
        score=validation(model,native,dev,cases)
        model.train()
        if not curve or score["primary"]<min(v["primary"] for v in curve):
            atomic_save(dict(config=config,step=step,model=model.state_dict(),metric=score),best)
        curve.append(dict(step=step,calls=calls,seconds=seconds,**score,**stats))
        print(seed,arm,step,score,stats,flush=True)

    model.train()
    if not curve:
        evaluate(0,{})
    start=perf_counter()
    observations=[]
    for step,(rows,burn) in enumerate(plan[offset:],offset+1):
        seq=source.load(rows,FRAMES*(burn+LEADS))
        h=seq[:,:,:FRAMES].contiguous()
        ctx=model.prepare(h)
        with torch.no_grad():
            for j in range(burn):
                h,_=release(model,native,ctx,h,j*FRAMES)
        opt.zero_grad(set_to_none=True)
        term,aux=[],[]
        prev,prev_truth=None,None
        for j in range(burn,burn+LEADS):
            h,_=release(model,native,ctx,h,j*FRAMES)
            target=seq[:,:,FRAMES*(j+1):FRAMES*(j+2)]
            err=h-target
            term.append((err/ctx[1]).square().mean())
            if prev is not None:
                if step==1:
                    assert_physics(prev_truth,target,NEAR)
                aux.append(penalties(*increments(prev,err,ctx[1],NEAR))[arm])
            prev,prev_truth=err,target
        field,bridge=torch.stack(term).mean(),torch.stack(aux).mean()
        (field+scale["weight"][arm]*bridge).backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        calls+=4*len(rows)*(burn+LEADS)
        observations.append((field.item(),bridge.item(),grad.item()))
        if step%80==0:
            seconds+=perf_counter()-start
            evaluate(step,dict(zip(("train_field","train_boundary","grad"),np.mean(observations,axis=0))))
            atomic_save(dict(config=config,model=model.state_dict(),optimizer=opt.state_dict(),
                             scheduler=lr.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                             step=step,calls=calls,seconds=seconds,curve=curve),resume)
            pd.DataFrame(curve).to_csv(table,index=False)
            observations.clear()
            start=perf_counter()
    assert calls==sum(4*len(rows)*(burn+LEADS) for rows,burn in plan)


def model_for(native,seed,arm,last=False,tag=TAG):
    assert tag==TAG
    if arm in ("simple","field"):
        return previous(native,seed,arm,last)
    model,parent,size=load(native,"independent",seed)
    if arm=="parent":
        return model,dict(seed=seed,arm=arm,sha256=parent,size=size)
    assert arm in MODES
    best,end,_=paths(seed,arm)
    state=torch.load(end,map_location="cpu")
    path=end if last else best
    chosen=state if last else torch.load(path,map_location="cpu")
    config=state["config"]
    assert state["step"]==STEPS and config==chosen["config"] and config["parent"]==parent
    assert config["backbone"]==sha(CHECKPOINT) and config["code"]==sha(Path(__file__))
    assert config["calibration"]==sha(calibration_path(seed))
    selected=min(state["curve"],key=lambda q:q["primary"])["step"]
    if not last:
        assert chosen["step"]==selected
    model.load_state_dict(chosen["model"])
    return model.eval(),dict(seed=seed,arm=arm,steps=STEPS,selected=selected,sha256=sha(path),
                             size=path.stat().st_size,calls=state["calls"],parameters=config["parameters"],
                             seconds=state["seconds"],schedule=config["schedule"],exposures=config["schedule"],
                             weight=config["weight"])


def audit(native,source,seed,plan):
    rows,_=plan[0]
    seq=source.load(rows,40)
    init=seq[:,:,:20].contiguous()
    model,_,_=load(native,"independent",seed)
    ctx=model.prepare(init)
    calls=[]
    def watch(_,args):
        if len(calls)%4==0:
            assert args[0].count_nonzero()==0
        calls.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(watch)
    try:
        p,_=release(model,native,ctx,init,0)
        q,_=release(model,native,ctx,p,20)
        old,next_=seq[:,:,20:40],seq[:,:,40:60]
        assert_physics(old,next_,NEAR)
        a,b=increments(p-old,q-next_,ctx[1],NEAR)
        c,d=increments(p,q,ctx[1],NEAR)
        torch.testing.assert_close(a-b,c-d,atol=2.e-5,rtol=2.e-5)
        arms={}
        for name,v in penalties(a,b).items():
            grad,=torch.autograd.grad(v,p,retain_graph=name!="boundary")
            assert grad.isfinite().all() and grad.norm()>0
            arms[name]=dict(aux=v.item(),previous_release_gradient=float(grad.norm()))
    finally:
        hook.remove()
    assert calls==[99,66,33,0]*2
    summary=dict(seed=seed,source=rows[0]["file"],starts=[r["start"] for r in rows],
                 target_alignment_exact=True,consistent_prediction_increments=True,native_steps=calls,arms=arms)
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("audit","train"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    p.add_argument("--arms",choices=MODES,nargs="+",default=MODES)
    args=p.parse_args()
    n=Native()
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev") if args.task=="train" else None
    for seed in args.seeds:
        plan=origins(source,seed)
        if args.task=="audit":
            audit(n,source,seed,plan)
        else:
            path=calibration_path(seed)
            scale=json.loads(path.read_text()) if path.is_file() else calibrate(n,source,seed,plan)
            assert scale["schedule"]==signature(plan[:CALIBRATION_BATCHES])
            for arm in args.arms:
                train(n,source,dev,seed,arm,plan,scale)
