"""Train with chronological or reversed temporal gradients from the next released window."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import paths as reference
from .boundary_supervision import release
from .contrast_evolution_score import components
from .data import Episodes, ROOT
from .full_residual_train import atomic_save, validation
from .matched_full_score import KEYS, PERIODS, load, name
from .parent_innovation_denoising_score import gain_difference
from .six_window_feedback import LEADS, STEPS, training_plan

TAG = "matched_temporal_gradient"
ARMS = ("chronological","reversed")
R = ROOT/"results"


def feedback(v, arm):
    """Keep the release unchanged and project only the gradient from later losses."""
    time_varying = v-v.mean(2,keepdim=True)
    proxy = time_varying if arm=="chronological" else time_varying.flip(2)
    return v.detach()+(proxy-proxy.detach())


def paths(seed,arm):
    stem = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt",ROOT/"weights"/f"{stem}_resume.pt",R/f"{stem}_curve.csv"


def signature(plan):
    rows = [([(r["file"],r["start"]) for r in batch],burn) for batch,burn in plan]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def fit(native, source, dev, seed, arm):
    model,parent,_ = load(native,"independent",seed)
    model.train()
    plan = training_plan(source,seed)
    ordinary = torch.load(reference("field",seed)[1],map_location="cpu")
    fingerprint = signature(plan)
    assert ordinary["config"]["parent"]==parent and ordinary["config"]["schedule"]==fingerprint
    config = dict(seed=seed,arm=arm,parent=parent,steps=STEPS,schedule=fingerprint,unroll=LEADS,
                  parameters=sum(v.numel() for v in model.parameters()),base=sha(CHECKPOINT),code=sha(Path(__file__)))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=1.e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00003)
    selected,resume,curve_path = paths(seed,arm)
    curve = []
    offset,calls,elapsed = 0,0,0.
    if resume.is_file():
        previous = torch.load(resume,map_location="cpu")
        assert previous["config"]==config
        offset,calls,elapsed,curve = (previous[k] for k in ("step","calls","seconds","curve"))
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        schedule.load_state_dict(previous["scheduler"])
        torch.set_rng_state(previous["rng"])
        torch.cuda.set_rng_state_all(previous["cuda_rng"])
    devcases = dev.cases(200,"dev")

    def measure(step, stats):
        model.eval()
        field = validation(model,native,dev,devcases)
        model.train()
        best = not curve or field["primary"]<min(v["primary"] for v in curve)
        curve.append(dict(step=step,calls=calls,seconds=elapsed,**field,**stats))
        if best:
            atomic_save(dict(config=config,model=model.state_dict(),step=step,metric=field),selected)
        print(seed,arm,step,field,flush=True)

    if offset==0:
        measure(0,{})
    samples = []
    start = perf_counter()
    for step,(rows,burn) in enumerate(plan[offset:],offset+1):
        seq = source.load(rows,20*(burn+LEADS))
        h = seq[:,:,:20].contiguous()
        ctx = model.prepare(h)
        with torch.no_grad():
            for j in range(burn):
                h,_ = release(model,native,ctx,h,20*j)

        optimizer.zero_grad(set_to_none=True)
        terms = []
        for j in range(burn,burn+LEADS):
            v,_ = release(model,native,ctx,h,20*j)
            error = (v-seq[:,:,20*(j+1):20*(j+2)])/ctx[1]
            terms.append(error.square().mean())
            h = feedback(v,arm).contiguous()
        loss = torch.stack(terms).mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        calls += 4*len(rows)*(burn+LEADS)
        samples.append((loss.item(),grad.item()))
        if step % 80==0:
            elapsed += perf_counter()-start
            a,b = np.mean(samples,axis=0)
            measure(step,dict(train_field=a,grad=b))
            atomic_save(dict(config=config,step=step,calls=calls,seconds=elapsed,model=model.state_dict(),
                             optimizer=optimizer.state_dict(),scheduler=schedule.state_dict(),curve=curve,
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),resume)
            pd.DataFrame(curve).to_csv(curve_path,index=False)
            samples.clear()
            start = perf_counter()
    assert calls==ordinary["calls"]


def score_path(seed,arm):
    return R/f"{TAG}_{seed}_{arm}_parts.csv.gz"


@torch.inference_mode()
def score(native,dev,seed,arm):
    model,parent,_ = load(native,"independent",seed)
    p,resume,_ = paths(seed,arm)
    ck = torch.load(p,map_location="cpu")
    later = torch.load(resume,map_location="cpu")
    assert ck["config"]==later["config"] and ck["config"]["parent"]==parent and later["step"]==STEPS
    assert ck["step"]==min(later["curve"],key=lambda v:v["primary"])["step"]
    model.load_state_dict(ck["model"])
    rows = []
    labels = []

    def observe(_, args):
        if not labels:
            assert args[0].count_nonzero()==0
        labels.append(int(args[1][0]))

    hook = native.net.net.register_forward_pre_hook(observe)
    try:
        for case in dev.cases(400,"dev"):
            seq = dev.load([case],400)
            h = seq[:,:,:20].contiguous()
            ctx = model.prepare(h)
            errors = []
            for t in range(0,400,20):
                labels.clear()
                h,_ = release(model,native,ctx,h,t)
                assert labels==[99,66,33,0]
                errors.append(h-seq[:,:,20+t:40+t])
            for lo,hi in PERIODS:
                rows.append(dict(file=case["file"],condition=case["re"],origin=case["start"],lo=lo,hi=hi,
                                 **components(errors[(lo-1)//20:hi//20])))
    finally:
        hook.remove()
    pd.DataFrame(rows).assign(weight_sha256=sha(p)).to_csv(score_path(seed,arm),index=False)
    print("scored",seed,arm,len(rows),flush=True)


def audit(native,source,seed):
    net,_,_ = load(native,"independent",seed)
    sample = source.cases(40,"fit",seed)[0]
    truth = source.load([sample],40)
    h = truth[:,:,:20].contiguous()
    ctx = net.prepare(h)
    labels = []

    def watch(_,args):
        labels.append(int(args[1][0]))

    hook = native.net.net.register_forward_pre_hook(watch)
    try:
        with torch.no_grad():
            parent,_ = release(net,native,ctx,h,0)
        variable = parent.detach().requires_grad_(True)
        newer,_ = release(net,native,ctx,variable,20)
        g, = torch.autograd.grad((newer-truth[:,:,40:60]).square().mean(),variable)
    finally:
        hook.remove()
    assert labels==[99,66,33,0]*2 and g.norm()>0
    wave = g-g.mean(2,keepdim=True)
    summaries = {}
    for arm in ARMS:
        routed = feedback(variable,arm)
        assert torch.equal(routed,parent)
        got, = torch.autograd.grad(routed,variable,grad_outputs=g)
        target = wave if arm=="chronological" else wave.flip(2)
        torch.testing.assert_close(got,target,atol=1.e-10,rtol=1.e-7)
        summaries[arm] = dict(norm=float(got.norm()),mean_max=float(got.mean(2).abs().max()),
                              cosine=float((got*g).sum()/got.norm()/g.norm()))
    info = dict(seed=seed,file=sample["file"],traces=labels,unmodified_norm=float(g.norm()),routed=summaries)
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)


def summarize(seeds):
    pairs,budget = [],[]
    for seed in seeds:
        scored = {}
        for arm in ARMS:
            selected,resume,_ = paths(seed,arm)
            best = torch.load(selected,map_location="cpu")
            state = torch.load(resume,map_location="cpu")
            scored[arm] = pd.read_csv(score_path(seed,arm))
            assert len(scored[arm])==144 and scored[arm].weight_sha256.unique().tolist()==[sha(selected)]
            budget.append(dict(seed=seed,arm=arm,selected=best["step"],calls=state["calls"],
                               schedule=state["config"]["schedule"],parameters=state["config"]["parameters"]))
        for arm in ("field","simple"):
            ckpath,other,_ = reference(arm,seed)
            best,state = [torch.load(p,map_location="cpu") for p in (ckpath,other)]
            file = R/f"boundary_supervision_{arm}_{seed}_parts.csv.gz"
            scored[arm] = pd.read_csv(file)
            assert len(scored[arm])==144 and scored[arm].weight_sha256.unique().tolist()==[sha(ckpath)]
            budget.append(dict(seed=seed,arm=arm,selected=best["step"],calls=state["calls"],
                               schedule=state["config"]["schedule"],parameters=state["config"]["parameters"]))
        scored["parent"] = pd.read_csv(R/f"{name('independent',seed)}_parts.csv.gz")
        merged = scored["chronological"][KEYS+["mse","within"]]
        for arm,df in scored.items():
            if arm!="chronological":
                merged = merged.merge(df[KEYS+["mse","within"]].rename(columns={"mse":arm,"within":f"{arm}_within"}),
                                      on=KEYS,validate="one_to_one")
        assert len(merged)==144
        for (lo,hi),v in merged.groupby(["lo","hi"]):
            files = v.groupby(["condition","file"]).mean(numeric_only=True)
            for arm in ("reversed","field","simple","parent"):
                f = files.assign(candidate=-files.mse,control=-files[arm],field_energy=files[arm])
                stat = gain_difference(f,"candidate","control")
                means = files.groupby(level=0).mean().mean()
                within = 100*(means[f"{arm}_within"]-means["within"])/means[arm]
                pairs.append(dict(seed=seed,lo=lo,hi=hi,control=arm,within_pp=within,**stat))
    b = pd.DataFrame(budget)
    assert b.groupby("seed").calls.nunique().eq(1).all() and b.groupby("seed").schedule.nunique().eq(1).all()
    b.to_csv(R/f"{TAG}_budget.csv",index=False)
    d = pd.DataFrame(pairs)
    d.to_csv(R/f"{TAG}_paired.csv",index=False)
    print(d.query("lo==21 and hi==200").round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("train","score","audit","summary"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    args = p.parse_args()
    if args.mode=="summary":
        summarize(args.seeds)
        raise SystemExit
    native = Native()
    dev = Episodes("dipred","dev") if args.mode!="audit" else None
    source = Episodes("dipred","fit") if args.mode!="score" else None
    for seed in args.seeds:
        if args.mode=="audit":
            audit(native,source,seed)
        else:
            for arm in ARMS:
                if args.mode=="train":
                    fit(native,source,dev,seed,arm)
                else:
                    score(native,dev,seed,arm)
