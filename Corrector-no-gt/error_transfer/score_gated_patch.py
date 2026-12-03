"""Audit gate recurrence and evaluate its matched and same-weight controls."""
import argparse
import copy
import json

import pandas as pd
import torch

from flow import Native, fields, records
from .conditional_window_score import timing_rows
from .data import Episodes
from .gated_patch_state import ARMS
from .local_pulse_credit import Trajectory
from .moving_patch_state import MovingPatchState, paths as moving_paths
from .reflected_residual_training import Reference
from .score_patch_tracking import summarize, tracking_metrics
from .score_signed_field import evaluate
from .signed_field_recurrence import UNIT
from .train_gated_patch import TAG, load, paths
from .train_signed_field import R, load as load_model, partitions

COMPARISONS=(("spatial","wide_simple"),("spatial","point"),("spatial","instant"),
             ("spatial","same_point"),("spatial","same_instant"),("spatial","moving"),
             ("spatial","simple"),("spatial","no_corrector"),("point","instant"),
             ("instant","wide_simple"),("wide_simple","simple"))


def perturbation_test(native,model,prefix):
    history=prefix.contiguous()
    raw=native(history)
    h,b=((x-native.mean)/native.std for x in (history,raw))
    with torch.no_grad():
        _,a,drive=model.parts(h,b)
        rows,cols=drive.shape[-2:]
        y,x=rows//2,cols//2
        pulse=torch.zeros_like(drive[:,0])
        pulse[:,0,y,x]=1.
        responses={}
        for mode in ("spatial","point","instant"):
            before=model.coefficient_sequence(drive,mode)
            after=model.coefficient_sequence(drive,mode,pulse)
            delta=(after-before)[:,1].clone()
            center=delta[:,:,y,x].norm().item()
            delta[:,:,y,x]=0.
            responses[mode]=dict(neighbor_delta=delta.norm().item(),center_delta=center)
        assert responses["spatial"]["neighbor_delta"]>0
        assert responses["point"]["neighbor_delta"]==0 and responses["point"]["center_delta"]>0
        assert responses["instant"]["neighbor_delta"]==responses["instant"]["center_delta"]==0
    return responses


def audit(native,model,sequence):
    history=sequence[:,:,:20].contiguous()
    response=perturbation_test(native,model,history)
    with Trajectory(native) as trace:
        first,_=trace.issue(model,None,history,0)
        later,_=trace.issue(model,None,first,20)
        loss=((later-sequence[:,:,40:60])/UNIT).square().mean()
        gradients=torch.autograd.grad(loss,(first,model.cell.gates.weight,model.cell.proposal.weight))
        assert trace.calls==8 and all(value.norm().item()>0 for value in gradients)
    return dict(two_window_calls=trace.calls,coefficients=response,
                previous_release_gradient=gradients[0].norm().item(),gate_gradient=gradients[1].norm().item(),
                proposal_gradient=gradients[2].norm().item())


def run(seed):
    native=Native()
    _,held=partitions(Episodes("dipred","fit"))
    dev=Episodes("dipred","dev")
    active,budget,timing={},{},{}
    for arm in ARMS:
        net,ledger=load(arm,seed)
        active[arm],budget[arm]=net,ledger
        timing[arm]=(net,ledger["weight"],paths(arm,seed)[0].stat().st_size)
    assert len({budget[k]["parameters"] for k in ARMS if k!="wide_simple"})==1
    for action in ("point","instant"):
        alternate=copy.copy(active["spatial"])
        alternate.arm=action
        active["same_"+action]=alternate
    active["simple"],budget["simple"]=load_model("simple",seed)
    active["moving"],budget["moving"]=load_model("propagate",seed,MovingPatchState,moving_paths)
    active["no_corrector"]=Reference(None)
    assert len({(x["schedule"],x["steps"],x["calls"]) for x in budget.values()})==1
    seq=fields([dict(records("development")[0],start=0)],0,60)
    verification=audit(native,active["spatial"],seq)
    stem=f"{TAG}_{seed}"
    (R/(stem+"_audit.json")).write_text(json.dumps(dict(training=budget,verification=verification),indent=2)+"\n")
    output=[]
    metrics=tracking_metrics(active["spatial"].basis)
    for role,ds in (("source_selection",held),("development",dev)):
        panels=[("paired400",400)]
        if role=="development":
            panels.append(("long800",800))
        for panel,horizon in panels:
            cases=ds.cases(horizon,"dev")
            for arm,model in active.items():
                result=evaluate(native,model,ds,cases,horizon,arm,extra_metrics=metrics)
                output.append(result.assign(dataset=role,panel=panel,seed=seed))
            print(role,panel,len(cases),flush=True)
    pd.concat(output,ignore_index=True).to_csv(R/(stem+"_windows.csv.gz"),index=False)
    summarize([seed],TAG,COMPARISONS)
    with torch.inference_mode():
        timing_rows(native,seed,timing,seq[:,:,:20].contiguous()).to_csv(R/(stem+"_runtime.csv"),index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--summary",type=int,nargs="+")
    args=parser.parse_args()
    if args.summary:
        summarize(args.summary,TAG,COMPARISONS)
    else:
        run(args.seed)
