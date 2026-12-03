"""Compare carried residual state on identical and autonomous histories."""
import argparse
import copy
import json

import pandas as pd
import torch

from flow import Native, fields, records
from .conditional_window_score import timing_rows
from .data import Episodes, groups
from .local_pulse_credit import Trajectory
from .moving_patch_state import MovingPatchState, paths as moving_paths
from .parent_innovation_denoising_score import gain_difference
from .rebased_patch_state import ARMS
from .reflected_residual_training import Reference
from .score_patch_tracking import summarize, tracking_metrics
from .score_signed_field import evaluate
from .signed_field_recurrence import UNIT
from .train_rebased_patch import TAG, load, paths
from .train_signed_field import R, load as load_model, partitions, paths as simple_paths

COMPARISONS = (("rebased","simple"),("rebased","history"),("rebased","restart"),
               ("history","restart"),("rebased","moving"),("rebased","cleared"),
               ("rebased","reversed"),("rebased","stale"),("rebased","no_corrector"))
ACTIONS = ("rebased","history","restart","cleared","reversed","stale")
LEADS = (("first",slice(0,1)),("first_four",slice(0,4)),("late",slice(4,20)),("full",slice(None)))


def axes_power(field):
    return field.square().mean((1,2,3,4))


def audit(native, model, example):
    prefix = example[:,:,:20].contiguous()
    context = model.prepare(prefix)
    with Trajectory(native) as trace:
        past, _ = trace.issue(model,context,prefix,0)
        memory = context.trend
        future, raw = trace.issue(model,context,past,20)
        loss = ((future-example[:,:,40:60])/UNIT).square().mean()
        previous, carry, kernel = torch.autograd.grad(loss,(past,memory,model.transport.weight))
        assert trace.calls==8 and all(value.norm().item()>0 for value in (previous,carry,kernel))
    original_context = model.prepare(prefix)
    original_context.trend = memory.detach()
    original_context.last = torch.zeros_like(memory)
    with torch.no_grad():
        delta = torch.zeros_like(memory)
        row,col = delta.size(-2)//2, delta.size(-1)//2
        delta[:,0,row,col] = 1.
        before, states, _ = model.correction(original_context,past,raw,native,20)
        original_context.trend = memory.detach() + delta
        after, changed, _ = model.correction(original_context,past,raw,native,20)
        outside = (changed[:,0]-states[:,0]).clone()
        outside[:,:,row,col] = 0.
        neighbor = outside.norm().item()
        assert neighbor>0 and (after-before).abs().max()>0
    retained_fields = (memory.numel()+context.last.numel())*memory.element_size()
    return dict(two_window_calls=trace.calls,previous_release_gradient=previous.norm().item(),
                carried_coefficient_gradient=carry.norm().item(),kernel_gradient=kernel.norm().item(),
                neighbor_response=neighbor,carry_bytes=retained_fields)


@torch.inference_mode()
def same_history(native,model,dataset,cases):
    output = []
    with Trajectory(native) as trace:
        for batch in groups(cases,4):
            seq = dataset.load(batch,200)
            history = seq[:,:,:20].contiguous()
            context = model.prepare(history)
            for t in range(0,200,20):
                previous = copy.copy(context)
                prediction, raw = trace.issue(model,context,history,t)
                if t:
                    truth = seq[:,:,t+20:t+40]
                    error = {"rebased":prediction-truth}
                    for action in ACTIONS[1:]:
                        correction,_,_ = model.correction(previous,history,raw,native,t,action)
                        error[action] = raw + correction - truth
                    normalized_target = model.coefficients(truth[:,:,0]-raw[:,:,0])
                    anchor = model.boundary(previous,history,raw,t)
                    trend_norm = previous.trend.square().mean((1,2,3))
                    base_mse = (anchor.anchor-normalized_target).square().mean((1,2,3))
                    rebased_mse = (anchor.anchor-anchor.trend-normalized_target).square().mean((1,2,3))
                    aux = list(zip(trend_norm.tolist(),base_mse.tolist(),rebased_mse.tolist()))
                    for action in ACTIONS:
                        scores = torch.stack([axes_power(error[action][:,:,sl]) for _,sl in LEADS],1).tolist()
                        for row,metrics,deltas in zip(batch,scores,aux):
                            output.append(dict(file=row["file"],condition=row["re"],origin=row["start"],t=t,arm=action,
                                               stored_trend_power=deltas[0],history_anchor_mse=deltas[1],
                                               rebased_anchor_mse=deltas[2],**dict(zip((name for name,_ in LEADS),metrics))))
                history = prediction
        assert trace.calls == len(cases)*40
    return pd.DataFrame(output),trace.calls


def matched(seeds):
    tables = [pd.read_csv(R/f"{TAG}_{seed}_same_history.csv.gz") for seed in seeds]
    df = pd.concat(tables,ignore_index=True)
    out = []
    for dataset,part in df.groupby("dataset"):
        for site, _ in LEADS:
            matrix = part.groupby(["condition","file","arm"])[site].mean().unstack()
            for control in ACTIONS[1:]:
                gain = gain_difference((-matrix).assign(field_energy=matrix[control]),"rebased",control)
                out.append(dict(dataset=dataset,site=site,control=control,**gain))
        baselines=part.query('arm=="rebased"').groupby(["condition","file"])[["history_anchor_mse","rebased_anchor_mse"]].mean()
        gain=gain_difference((-baselines).assign(field_energy=baselines.history_anchor_mse),
                             "rebased_anchor_mse","history_anchor_mse")
        out.append(dict(dataset=dataset,site="anchor_coordinates",control="history",**gain))
    pd.DataFrame(out).to_csv(R/(TAG+"_"+"_".join(map(str,seeds))+"_same_history_paired.csv"),index=False)


def run(seed):
    native = Native()
    _, held = partitions(Episodes("dipred","fit"))
    dev = Episodes("dipred","dev")
    nets,budget,timing = {},{},{}
    for arm in ARMS:
        net,ledger=load(arm,seed)
        nets[arm],budget[arm]=net,ledger
        timing[arm]=(net,ledger["weight"],paths(arm,seed)[0].stat().st_size)
    simple,simple_ledger=load_model("simple",seed)
    moving,moving_ledger=load_model("propagate",seed,MovingPatchState,moving_paths)
    nets.update(simple=simple,moving=moving,no_corrector=Reference(None))
    budget.update(simple=simple_ledger,moving=moving_ledger)
    assert len({(v["steps"],v["schedule"],v["calls"]) for v in budget.values()})==1
    timing["simple"]=(simple,simple_ledger["weight"],simple_paths("simple",seed)[0].stat().st_size)
    for action in ("cleared","reversed","stale"):
        edited=copy.copy(nets["rebased"])
        edited.arm=action
        nets[action]=edited
    example=fields([dict(records("development")[0],start=0)],0,60)
    verification=audit(native,nets["rebased"],example)
    windows,common,extra=[],[],{}
    field_metrics=tracking_metrics(nets["rebased"].basis)
    for dataset,ds in (("source_selection",held),("development",dev)):
        panels=[("paired400",400)]
        if dataset=="development":
            panels.append(("long800",800))
        for panel,horizon in panels:
            cases=ds.cases(horizon,"dev")
            for arm,model in nets.items():
                scores=evaluate(native,model,ds,cases,horizon,arm,extra_metrics=field_metrics)
                windows.append(scores.assign(dataset=dataset,panel=panel,seed=seed))
            print(dataset,panel,len(cases),flush=True)
        effect,extra[dataset] = same_history(native,nets["rebased"],ds,ds.cases(200,"dev"))
        common.append(effect.assign(dataset=dataset,seed=seed))
    stem = f"{TAG}_{seed}"
    pd.concat(windows,ignore_index=True).to_csv(R/(stem+"_windows.csv.gz"),index=False)
    pd.concat(common,ignore_index=True).to_csv(R/(stem+"_same_history.csv.gz"),index=False)
    (R/(stem+"_audit.json")).write_text(json.dumps(dict(train=budget,verification=verification,
                                                       common_history_calls=extra),indent=2)+"\n")
    summarize([seed],TAG,COMPARISONS)
    matched([seed])
    with torch.inference_mode():
        timing_rows(native,seed,timing,example[:,:,:20].contiguous()).to_csv(R/(stem+"_runtime.csv"),index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--summary",type=int,nargs="+")
    args=parser.parse_args()
    if args.summary:
        summarize(args.summary,TAG,COMPARISONS)
        matched(args.summary)
    else:
        run(args.seed)
