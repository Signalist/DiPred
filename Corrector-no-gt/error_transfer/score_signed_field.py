"""Paired autonomous scoring, counterfactual state use and spatial impulse verification."""
import argparse
import copy
import json

import numpy as np
import pandas as pd
import torch

from flow import Native, sha
from .conditional_window_score import timing_rows
from .data import Episodes, groups
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .reflected_residual_training import Reference
from .signed_field_recurrence import ARMS, UNIT
from .train_signed_field import R, TAG, load, partitions, paths

PERIODS = ((1,20),(21,40),(21,200),(1,200),(161,200),(201,400),(401,800),(1,800))
DIMS = (1,2,3,4)


@torch.inference_mode()
def evaluate(native, model, dataset, rows, horizon, label, extra_metrics=None):
    output = []
    with Trajectory(native) as trace:
        for batch in groups(rows,4):
            truth = dataset.load(batch,horizon)
            history = truth[:,:,:20].contiguous()
            context = model.prepare(history)
            last = None
            for t in range(0,horizon,20):
                history, raw = trace.issue(model,context,history,t)
                error = history-truth[:,:,t+20:t+40]
                dc = error.mean(2,keepdim=True)
                delta = error.diff(dim=2)
                boundary = ((error[:,:,:1]-last).square().mean(DIMS) if last is not None
                            else torch.full_like(error[:,0,0,0,0],float("nan")))
                stats = torch.stack((error.square().mean(DIMS),dc.square().mean(DIMS),
                                     (error-dc).square().mean(DIMS),delta.square().mean(DIMS),
                                     boundary,(history-raw).square().mean(DIMS)),1).cpu().tolist()
                if extra_metrics is None:
                    extra = [{} for _ in batch]
                else:
                    measured = extra_metrics(history, raw, truth[:,:,t+20:t+40])
                    extra = [dict(zip(measured,values)) for values in zip(*(x.tolist() for x in measured.values()))]
                for r,metrics,additional in zip(batch,stats,extra):
                    output.append(dict(arm=label,file=r["file"],condition=r["re"],origin=r["start"],t=t,
                                       **dict(zip(("mse","mean_field","within","frame_difference","boundary","correction"),
                                                  metrics)),**additional))
                last = error[:,:,-1:]
        assert trace.calls == len(rows)*4*horizon//20
    return pd.DataFrame(output)


def summarize(data):
    results = []
    comparisons = [(arm, "simple") for arm in ARMS if arm!="simple"]
    comparisons += [("simple","no_corrector"),("spatial","no_corrector"),("spatial","point"),
                    ("spatial","instant"),("spatial","spatial_as_point"),("spatial","spatial_as_instant")]
    for (dataset, panel),rows in data.groupby(["dataset","panel"]):
        for lo,hi in PERIODS:
            view = rows[(rows.t>=lo-1)&(rows.t<hi)]
            if len(view)==0 or view.t.max()!=hi-20:
                continue
            for metric in ("mse","within","frame_difference"):
                matrix = view.groupby(["condition","file","arm"])[metric].mean().unstack()
                for candidate,control in comparisons:
                    gain = gain_difference((-matrix).assign(field_energy=matrix[control]),candidate,control)
                    means = matrix.groupby(level=0).mean().mean()
                    results.append(dict(dataset=dataset,panel=panel,lo=lo,hi=hi,metric=metric,
                                        candidate=candidate,control=control,value=means[candidate],
                                        reference=means[control],**gain))
    return pd.DataFrame(results)


def audit(native, model, x, truth):
    history = x.contiguous()
    raw = native(history)
    h,b = ((v-native.mean)/native.std for v in (history,raw))
    with torch.no_grad():
        drive,gate = model.drivers(h,b)
        pulse = torch.zeros_like(drive[:,:,0])
        cy,cx = drive.shape[-2]//2,drive.shape[-1]//2
        pulse[:,0,cy,cx] = 1.
        assert (drive!=0).any()
        neighbors = {}
        for arm in ("spatial","point","instant"):
            delta = model.evolution(drive,gate,arm,pulse)-model.evolution(drive,gate,arm)
            outside = delta[:,:,1].clone()
            outside[:,:,cy,cx] = 0
            neighbors[arm] = outside.square().sum().sqrt().item()
        assert neighbors["spatial"]>0 and neighbors["point"]==neighbors["instant"]==0
    with Trajectory(native) as trace:
        first,_ = trace.issue(model,None,history,0)
        second,_ = trace.issue(model,None,first,20)
        loss = ((second-truth[:,:,40:60])/UNIT).square().mean()
        release_gradient, core_gradient = torch.autograd.grad(loss,(first,model.transition))
        assert trace.calls==len(history)*8
        assert release_gradient.norm()>0 and core_gradient.norm()>0
    return dict(neighbor_change_L2=neighbors,late_grad_first_release=release_gradient.norm().item(),
                late_grad_state_kernel=core_gradient.norm().item(),two_window_calls=trace.calls,
                frozen_backbone=not any(p.requires_grad for p in native.net.parameters()))


def run(seed):
    native = Native()
    source, held = partitions(Episodes("dipred","fit"))
    dev = Episodes("dipred","dev")
    active = {}
    budget = {}
    retimed = {}
    for arm in ARMS:
        model, ledger = load(arm,seed)
        active[arm] = model
        budget[arm] = ledger
        retimed[arm] = (model,ledger["weight"],paths(arm,seed)[0].stat().st_size)
    assert len({(v["schedule"],v["calls"],v["parameters"],v["steps"]) for v in budget.values()}) == 1
    for alternative in ("point","instant"):
        altered = copy.copy(active["spatial"])
        altered.arm = alternative
        active[f"spatial_as_{alternative}"] = altered
    active["no_corrector"] = Reference(None)
    truth = dev.load(dev.cases(200,"dev")[:1],40)
    report = audit(native,active["spatial"],truth[:,:,:20],truth)
    report["train"] = budget
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    data = []
    for dataset, ds in (("source_selection",held),("development",dev)):
        panels = [("paired400",ds.cases(400,"dev"),400)]
        if dataset == "development":
            panels.append(("long800",ds.cases(800,"dev"),800))
        for panel,rows,horizon in panels:
            if not rows:
                continue
            for name, model in active.items():
                scores = evaluate(native,model,ds,rows,horizon,name)
                data.append(scores.assign(dataset=dataset,panel=panel,seed=seed))
            print(dataset,panel,len(rows),flush=True)
    data = pd.concat(data,ignore_index=True)
    data.to_csv(R/f"{TAG}_{seed}_windows.csv.gz",index=False)
    table = summarize(data)
    table.to_csv(R/f"{TAG}_{seed}_paired.csv",index=False)
    print(table.query('panel=="paired400" and metric=="mse" and lo==21 and hi==200').to_string(index=False),flush=True)
    with torch.inference_mode():
        runtime = timing_rows(native,seed,retimed,truth[:,:,:20].contiguous())
    runtime.to_csv(R/f"{TAG}_{seed}_runtime.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    run(parser.parse_args().seed)
