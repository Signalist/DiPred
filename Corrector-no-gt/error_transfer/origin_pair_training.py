"""Supervise differences between natural rollouts from nearby measured origins."""
import argparse
from collections import Counter
import hashlib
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
from .six_window_feedback import LEADS, STEPS

TAG = "origin_pair_training"
R = ROOT/"results"
LEARNERS = ("near","far")
ARMS = (*LEARNERS,"field","simple")
NEAR = 4
FAR = 128
PARTNERS = {"near": ((0,1),(2,3)), "far": ((0,2),(1,3))}
CALIBRATION_BATCHES = 16
EXTRA_FRACTION = .10


def origins(data,seed):
    """Four origins in each file allow near and far pairing with identical observations."""
    rng=np.random.default_rng(seed+27731)
    counts=Counter(r["re"] for r in data.rows)
    mass=np.array([1/counts[r["re"]] for r in data.rows])
    plan=[]
    for _ in range(STEPS):
        row=data.rows[int(rng.choice(len(data.rows),p=mass/mass.sum()))]
        burn=int(rng.integers(0,5))
        limit=row["frames"]-20*(burn+LEADS+1)-FAR-NEAR
        assert limit>=0
        base=NEAR*int(rng.integers(limit//NEAR+1))
        group=[dict(row,start=base+t) for t in (0,NEAR,FAR,FAR+NEAR)]
        plan.append((group,burn))
    return plan


def differences(field,units,arm):
    p,q=zip(*PARTNERS[arm])
    common=(.5*(units[list(p)].square()+units[list(q)].square())).sqrt()
    return .5*(field[list(p)]-field[list(q)])/common


def paths(seed,arm):
    stem=f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt",ROOT/"weights"/f"{stem}_resume.pt",R/f"{stem}_curve.csv"


def calibration_path(seed):
    return R/f"{TAG}_{seed}_source_scale.json"


@torch.inference_mode()
def calibrate(native,source,seed,plan):
    net,parent,_=load(native,"independent",seed)
    before=0
    sums={k:[] for k in ("field",*LEARNERS)}
    for rows,burn in plan[:CALIBRATION_BATCHES]:
        truth=source.load(rows,20*(burn+LEADS))
        h=truth[:,:,:20].contiguous()
        ctx=net.prepare(h)
        for j in range(burn+LEADS):
            h,_=release(net,native,ctx,h,20*j)
            if j>=burn:
                e=h-truth[:,:,20*(j+1):20*(j+2)]
                sums["field"].append(float((e/ctx[1]).square().mean()))
                for arm in LEARNERS:
                    sums[arm].append(float(differences(e,ctx[1],arm).square().mean()))
        before+=4*len(rows)*(burn+LEADS)
    means={k:float(np.mean(v)) for k,v in sums.items()}
    assert all(np.isfinite(v) and v>0 for v in means.values())
    info=dict(seed=seed,parent=parent,role="fit",batches=CALIBRATION_BATCHES,extra_calls=before,
              source_schedule=signature(plan[:CALIBRATION_BATCHES]),means=means,
              desired_fraction=EXTRA_FRACTION,
              weight={arm:EXTRA_FRACTION*means["field"]/means[arm] for arm in LEARNERS})
    calibration_path(seed).write_text(json.dumps(info,indent=2)+"\n")
    print("calibration",info,flush=True)
    return info


def fit(native,source,dev,seed,arm,plan,anchor):
    kind="matched_simple" if arm=="simple" else "independent"
    net,parent,_=load(native,kind,seed)
    weight=anchor["weight"].get(arm,0.)
    cfg=dict(seed=seed,arm=arm,parent=parent,steps=STEPS,unroll=LEADS,near=NEAR,far=FAR,
             schedule=signature(plan),source_scale_sha256=sha(calibration_path(seed)),
             weight=weight,backbone=sha(CHECKPOINT),code=sha(Path(__file__)),
             parameters=sum(p.numel() for p in net.parameters()))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=1.e-5)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00003)
    best,last,curve_path=paths(seed,arm)
    offset,calls,seconds,curve=0,0,0.,[]
    if last.exists():
        state=torch.load(last,map_location="cpu")
        assert state["config"]==cfg
        offset,calls,seconds,curve=[state[k] for k in ("step","calls","seconds","curve")]
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    devcases=dev.cases(200,"dev")

    def record(step,stats):
        net.eval()
        val=validation(net,native,dev,devcases)
        net.train()
        if not curve or val["primary"]<min(v["primary"] for v in curve):
            atomic_save(dict(config=cfg,model=net.state_dict(),step=step,metric=val),best)
        curve.append(dict(step=step,calls=calls,seconds=seconds,**val,**stats))
        print(seed,arm,step,val,flush=True)

    net.train()
    if offset==0:
        record(0,{})
    timer=perf_counter()
    reports=[]
    for step,(rows,burn) in enumerate(plan[offset:],offset+1):
        truth=source.load(rows,20*(burn+LEADS))
        h=truth[:,:,:20].contiguous()
        ctx=net.prepare(h)
        with torch.no_grad():
            for j in range(burn):
                h,_=release(net,native,ctx,h,j*20)
        optimizer.zero_grad(set_to_none=True)
        full,near,far=(h.new_zeros(()) for _ in range(3))
        for j in range(burn,burn+LEADS):
            h,_=release(net,native,ctx,h,j*20)
            error=h-truth[:,:,20*(j+1):20*(j+2)]
            full=full+(error/ctx[1]).square().mean()
            near=near+differences(error,ctx[1],"near").square().mean()
            far=far+differences(error,ctx[1],"far").square().mean()
        structure={"near":near,"far":far}.get(arm)
        loss=(full if structure is None else full+weight*structure)/LEADS
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls+=4*len(rows)*(burn+LEADS)
        reports.append((float(full.detach()/LEADS),float(near.detach()/LEADS),float(far.detach()/LEADS),gn.item()))
        if step%80==0:
            seconds+=perf_counter()-timer
            a,b,c,d=np.mean(reports,axis=0)
            record(step,dict(train_field=a,train_near_difference=b,train_far_difference=c,grad=d))
            atomic_save(dict(config=cfg,step=step,calls=calls,seconds=seconds,curve=curve,
                             model=net.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),last)
            pd.DataFrame(curve).to_csv(curve_path,index=False)
            reports.clear()
            timer=perf_counter()
    assert calls==sum(4*len(rows)*(burn+LEADS) for rows,burn in plan)


def trained(native,seed,arm,last=False):
    best,resume,_=paths(seed,arm)
    ck,state=[torch.load(p,map_location="cpu") for p in (best,resume)]
    kind="matched_simple" if arm=="simple" else "independent"
    net,parent,_=load(native,kind,seed)
    assert ck["config"]==state["config"] and state["step"]==STEPS
    assert ck["config"]["parent"]==parent and ck["config"]["backbone"]==sha(CHECKPOINT)
    assert ck["step"]==min(state["curve"],key=lambda r:r["primary"])["step"]
    net.load_state_dict(state["model"] if last else ck["model"])
    p=resume if last else best
    # The shared scorer records the same pairing schedule digest in every arm.
    return net.eval(),dict(seed=seed,arm=arm,steps=state["step"],selected=ck["step"],sha256=sha(p),
                          size=p.stat().st_size,calls=state["calls"],parameters=state["config"]["parameters"],
                          seconds=state["seconds"],schedule=state["config"]["schedule"],
                          exposures=state["config"]["schedule"],weight=state["config"]["weight"])


def audit(native,source,seed,plan):
    rows,_=plan[0]
    seq=source.load(rows,40)
    x=seq[:,:,:20].contiguous()
    net,_,_=load(native,"independent",seed)
    ctx=net.prepare(x)
    trace=[]
    def observe(_,args):
        if len(trace)%4==0:
            assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(observe)
    try:
        parent,_=release(net,native,ctx,x,0)
        child,raw=release(net,native,ctx,parent,20)
        label=seq[:,:,40:60]
        error=child-label
        results={}
        for arm in LEARNERS:
            observed=differences(error,ctx[1],arm)
            exact=differences(child,ctx[1],arm)-differences(label,ctx[1],arm)
            torch.testing.assert_close(observed,exact,atol=2.e-5,rtol=2.e-5)
            err=differences(child-raw,ctx[1],arm)-differences(label-raw,ctx[1],arm)
            torch.testing.assert_close(observed,err,atol=2.e-5,rtol=2.e-5)
            (g,)=torch.autograd.grad(observed.square().mean(),parent,retain_graph=arm=="near")
            assert g.isfinite().all() and g.norm()>0
            results[arm]=dict(error=float(observed.detach().square().mean()),closed_loop_gradient=float(g.norm()))
    finally:
        hook.remove()
    assert trace==[99,66,33,0]*2
    assert all(not p.requires_grad for p in native.net.parameters())
    info=dict(seed=seed,file=rows[0]["file"],starts=[r["start"] for r in rows],native_calls=trace,arms=results)
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)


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
        plan=origins(source,seed)
        if args.task=="audit":
            audit(native,source,seed,plan)
        else:
            path=calibration_path(seed)
            anchor=json.loads(path.read_text()) if path.exists() else calibrate(native,source,seed,plan)
            assert anchor["source_schedule"]==signature(plan[:CALIBRATION_BATCHES])
            for arm in args.arms:
                fit(native,source,dev,seed,arm,plan,anchor)
