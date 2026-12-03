"""Test whether optimizing shared signed corrections across physical regimes improves transfer."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import timing_rows
from .data import Episodes, ROOT, groups
from .feedback_factor_swap import PULSES
from .fixed_norm_future_residual import FRAMES, build
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .multiscale_residual_score import NativeOnly
from .parent_innovation_denoising_score import gain_difference
from .phase_coverage_response import attach, cases
from .phase_coverage_rollout import CoverageForecast, rollout
from .signed_child_response import AXES, R, RESPONSE_FLOOR, child_rollout, collect, proposed, score

TAG = "regime_balanced_response"
ARMS = ("robust","permuted","uniform")
STEPS = 480
EMA = .9
TEMPERATURE = 8.
UNIFORM_WEIGHT = .2


def plan_for(keys, seed):
    source = keys[keys.kind.eq("train")]
    by_file = source.drop_duplicates("file").set_index("file").condition.sort_index()
    regimes = sorted(by_file.unique())
    order = torch.randperm(len(by_file),generator=torch.Generator().manual_seed(seed+736)).tolist()
    swapped = dict(zip(by_file.index,by_file.iloc[order]))
    physical = dict(by_file)
    assert any(physical[f]!=swapped[f] for f in by_file.index)
    label = [{f:regimes.index(r) for f,r in x.items()} for x in (physical,swapped)]
    choose = {}
    for (t,re), examples in source.groupby(["t","condition"],sort=True):
        choose[int(t),re] = examples.index.to_list()
    gen = torch.Generator().manual_seed(seed+807)
    plan = []
    for _ in range(STEPS):
        when = PULSES[int(torch.randint(len(PULSES),(),generator=gen))]
        picked = [choose[when,re][int(torch.randint(len(choose[when,re]),(),generator=gen))] for re in regimes]
        files = keys.loc[picked,"file"]
        plan.append(dict(t=when,idx=picked,physical=[label[0][f] for f in files],
                        permuted=[label[1][f] for f in files]))
    return plan, regimes, dict(zip(by_file.index,map(float,by_file.values))), {k:float(v) for k,v in swapped.items()}


def group_loss(loss, risk, membership, robust):
    if not robust:
        return loss.mean(), torch.ones_like(loss)/len(loss)
    groups = len(risk)
    counts = torch.bincount(membership,minlength=groups)
    numer = torch.zeros_like(risk).scatter_add_(0,membership,loss.detach())
    update = EMA*risk+(1.-EMA)*numer/counts.clamp_min(1)
    risk.copy_(torch.where(counts>0,update,risk))
    mix = (1.-UNIFORM_WEIGHT)*(TEMPERATURE*risk).softmax(0)+UNIFORM_WEIGHT/groups
    weights = mix[membership]/counts[membership]
    weights = weights/weights.sum()
    return (weights*loss).sum(), weights


def fit(native, core, bank, plan, regimes, seed, arm, cfg):
    torch.manual_seed(seed)
    base, _, _ = build(native,seed,"ordered")
    reader = base.read.train()
    optimizer = torch.optim.AdamW(reader.parameters(),lr=.0015,weight_decay=1.e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00015)
    risk = torch.zeros(len(regimes),device="cuda")
    prefixes, histories, inputs, targets, children = bank
    log, result, weight_history = [], [], []
    start = perf_counter()
    with Trajectory(native) as trace:
        for step,batch in enumerate(plan,1):
            idx = batch["idx"]
            prefix, h, values, target, baseline = [v[idx] for v in bank]
            unit = core.prepare(prefix)[1]
            delta = proposed(reader,values,unit)
            possible = torch.cat((h+delta,h-delta))
            candidates = child_rollout(trace,core,prefix.repeat(2,1,1,1,1),possible,batch["t"]+FRAMES)
            plus,minus = candidates.chunk(2)
            signed = ((plus-minus)*.5)/unit
            error = (target-baseline)/unit
            denominator = signed.square().mean(AXES).clamp_min(RESPONSE_FLOOR**2).sqrt()
            denominator = denominator*error.square().mean(AXES).clamp_min(1.e-12).sqrt()
            losses = -(signed*error).mean(AXES)/denominator
            key="permuted" if arm=="permuted" else "physical"
            group = torch.tensor(batch[key],device="cuda")
            loss,weights = group_loss(losses,risk,group,arm!="uniform")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(reader.parameters(),2.,error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            log.append((float(loss.detach()),float(losses.mean().detach()),float(gradient)))
            for r,w,g in zip(regimes,weights.detach().tolist(),batch["physical"]):
                assert r==regimes[g]
                weight_history.append(dict(arm=arm,step=step,condition=float(r),weight=w))
            if step%80==0:
                m = torch.tensor(log).mean(0).tolist()
                result.append(dict(arm=arm,step=step,tilted_loss=m[0],uniform_loss=m[1],gradient=m[2],
                                   seconds=perf_counter()-start,sample_calls=trace.calls))
                print(result[-1],flush=True)
                log.clear()
        assert trace.calls==8*len(regimes)*STEPS
    tag = f"{TAG}_{seed}_{arm}"
    atomic_save(dict(config=dict(**cfg,arm=arm,parameters=sum(v.numel() for v in reader.parameters())),
                     reader=reader.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                     risk=risk,curve=result,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),
                ROOT/"weights"/f"{tag}_resume.pt")
    pd.DataFrame(result).to_csv(R/f"{tag}_curve.csv",index=False)
    return reader.eval(),pd.DataFrame(weight_history)


def evaluate(native,core,learners,keys,bank,dev_keys,dev_bank):
    sets = [("dev",dev_keys,dev_bank)]
    for role,mask in (("held_re",keys.kind.eq("held_re")),("same_file_later",keys.kind.eq("same_file_later")),
                      ("fit_common",keys.kind.eq("train") & keys["sparse"])):
        rows = torch.tensor(keys.index[mask].to_list(),device="cuda")
        sets.append((role,keys.loc[mask].reset_index(drop=True),tuple(v[rows] for v in bank)))
    tables, costs = [], {}
    for role,k,b in sets:
        d,costs[role] = score(native,core,learners,b,k,role,arms=ARMS,reverse_output=False)
        tables.append(d.replace({"mode":{"reverse_ordered":"reverse_robust"}}))
    return pd.concat(tables),costs


def summarize(table):
    pairs = [(m,"none") for m in (*ARMS,"oracle","reverse_robust")]
    pairs.extend(("robust",c) for c in ("uniform","permuted","reverse_robust"))
    rows = []
    for role,r in table.groupby("role"):
        for case,x in [("equal_Re",r),*r.groupby("condition")]:
            stats = x.groupby(["condition","file","mode"]).mse.mean().unstack("mode")
            for candidate,control in pairs:
                v = (-stats).assign(field_energy=stats[control])
                rows.append(dict(role=role,condition=case,candidate=candidate,control=control,
                                 **gain_difference(v,candidate,control)))
    result=pd.DataFrame(rows)
    result.to_csv(R/f"{TAG}_paired.csv",index=False)
    shape = table.groupby(["role","mode","condition","file"])[["cosine","dose"]].mean()
    shape.groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean().to_csv(R/f"{TAG}_geometry.csv")
    print(result.query('condition=="equal_Re"').round(6).to_string(index=False),flush=True)


def release_scores(native,dev,learners,seed):
    models={}
    for arm,reader in learners.items():
        parent,checksum,_ = load(native,"independent",seed)
        net = CoverageForecast(parent,"ordered").cuda()
        net.read.load_state_dict(reader.state_dict())
        w = ROOT/"weights"/f"{TAG}_{seed}_{arm}_release.pt"
        src = ROOT/"weights"/f"{TAG}_{seed}_{arm}_resume.pt"
        atomic_save(dict(model=net.state_dict(),reader=sha(src),core=checksum,backbone=sha(CHECKPOINT),
                         first_window_branch=False),w)
        models[arm]=(net.eval(),sha(w),w.stat().st_size)
    models["parent"]=load(native,"independent",seed)
    models["simple"]=load(native,"matched_simple",seed)
    models["no_corrector"]=(NativeOnly(),sha(CHECKPOINT),0)
    rollout(native,dev,seed,models,tag=TAG,arms=ARMS)
    x=dev.load(dev.cases(200,"dev")[:1],0).contiguous()
    timing_rows(native,seed,{k:v for k,v in models.items() if k!="no_corrector"},x).to_csv(
        R/f"{TAG}_{seed}_runtime.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    native=Native()
    core,digest,_=load(native,"independent",args.seed)
    core.requires_grad_(False)
    source=Episodes("dipred","fit")
    manifest,held,omitted=cases(source)
    keys,bank,source_budget=collect(native,core,source,"fit",case_batches=list(groups(manifest,4)),omitted=omitted)
    keys=attach(keys,manifest)
    plan,regimes,physical,permuted=plan_for(keys,args.seed)
    cfg = dict(seed=args.seed,core=digest,backbone=sha(CHECKPOINT),code=sha(Path(__file__)),held=held,
               trainer=sha(Path(__file__).with_name("signed_child_response.py")),steps=STEPS,
               source=source_budget,regimes=list(map(float,regimes)),ema=EMA,temperature=TEMPERATURE,
               uniform_weight=UNIFORM_WEIGHT,training_calls_per_arm=8*len(regimes)*STEPS,
               sampled=len({(step["t"],j) for step in plan for j in step["idx"]}))
    readers,weights = {}, []
    for arm in ARMS:
        readers[arm], log = fit(native,core,bank,plan,regimes,args.seed,arm,cfg)
        weights.append(log)
    pd.concat(weights).to_csv(R/f"{TAG}_{args.seed}_weights.csv.gz",index=False)
    pd.DataFrame(dict(file=list(physical),physical=list(physical.values()),
                       permuted=[permuted[f] for f in physical])).to_csv(R/f"{TAG}_{args.seed}_groups.csv",index=False)
    dev=Episodes("dipred","dev")
    dev_keys,dev_bank,dev_budget=collect(native,core,dev,"dev")
    records,eval_budget=evaluate(native,core,readers,keys,bank,dev_keys,dev_bank)
    records.to_csv(R/f"{TAG}_files.csv.gz",index=False)
    (R/f"{TAG}_{args.seed}_budget.json").write_text(json.dumps(dict(**cfg,dev=dev_budget,
                                                                evaluation_calls=eval_budget),indent=2)+"\n")
    summarize(records)
    release_scores(native,dev,readers,args.seed)
