"""Learn where the previous signed residual coefficients should be sampled."""
import argparse
import copy
import json

import pandas as pd
import torch

from flow import Native, fields, records
from .conditional_window_score import timing_rows
from .data import Episodes
from .field_warp import warp
from .reflected_residual_training import Reference
from .score_patch_tracking import summarize, tracking_metrics
from .score_signed_field import evaluate
from .source_patch_chart import SourceChart
from .train_signed_field import R, ROOT, load as load_model, partitions, paths as simple_paths, plan, train
from .train_source_patch_chart import load as load_chart

TAG="moving_patch_state"
ARMS=("propagate","instant","innovation")
COMPARISONS=(("propagate","simple"),("propagate","instant"),("propagate","innovation"),
             ("propagate","zero_shift"),("propagate","reverse_shift"),("propagate","source_spatial"),
             ("propagate","no_corrector"),("innovation","instant"))


class MovingPatchState(SourceChart):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("energy_spatial")
        self.update=arm

    def evolve(self, drive, gates, mode):
        # Two outputs condition the two pairs of modes. The other two predict
        # the destination-to-source displacement, in units of 4x4 patches.
        displacement = 2.*(gates[:,:,2:]-.5)
        keep = gates[:,:,:2].repeat_interleave(2,dim=2)
        if mode=="reverse_shift":
            displacement=-displacement
        if mode=="zero_shift":
            displacement=torch.zeros_like(displacement)
        state=drive[:,0]
        sequence=[state]
        for lead in range(1,drive.size(1)):
            current=drive[:,lead]
            if mode=="instant":
                carried=warp(current.unsqueeze(2),displacement[:,lead].unsqueeze(2)).squeeze(2)
            elif mode=="innovation":
                innovation=warp(current.unsqueeze(2),displacement[:,lead].unsqueeze(2)).squeeze(2)
                state=innovation + keep[:,lead]*(state+self.transport(state.tanh()))
                sequence.append(state)
                continue
            else:
                carried=warp(state.unsqueeze(2),displacement[:,lead].unsqueeze(2)).squeeze(2)
            state=current+keep[:,lead]*(carried+self.transport(carried.tanh()))
            sequence.append(state)
        return torch.stack(sequence,dim=1)


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),R/(stem+"_curve.csv")


def diagnostics(native,net,example):
    history=example[:,:,:20].contiguous()
    raw=native(history)
    h,b=((value-native.mean)/native.std for value in (history,raw))
    shift=[]
    def gate_hook(_,inputs,output):
        gate=output.reshape(len(h),20,4,8,16).sigmoid()
        shift.append(2.*(gate[:,:,2:]-.5))
    handle=net.gate.register_forward_hook(gate_hook)
    try:
        correction,*_=net.parts(h,b)
    finally:
        handle.remove()
    with torch.no_grad():
        alternative=net.parts(h,b,"zero_shift")[0]
    grad=torch.autograd.grad(correction.square().mean(),net.gate.weight)[0]
    assert len(shift)==1 and grad[2:].norm().item()>0
    assert (correction-alternative).norm().item()>0
    return dict(displacement_rms_patches=shift[0].square().mean().sqrt().item(),
                gate_gradient_in_shift_outputs=grad[2:].norm().item(),
                normalized_release_difference=(correction-alternative).square().mean().sqrt().item())


def score(native,held,seed):
    dev=Episodes("dipred","dev")
    nets,budget,timing={},{},{}
    for arm in ARMS:
        net,ledger=load_model(arm,seed,MovingPatchState,paths)
        nets[arm],budget[arm]=net,ledger
        timing[arm]=(net,ledger["weight"],paths(arm,seed)[0].stat().st_size)
    simple,simple_budget=load_model("simple",seed)
    standard,chart_budget=load_chart("energy_spatial",seed)
    assert len({(x["schedule"],x["calls"],x["steps"]) for x in (*budget.values(),simple_budget,chart_budget)})==1
    nets.update(simple=simple,no_corrector=Reference(None),source_spatial=standard)
    timing["simple"]=(simple,simple_budget["weight"],simple_paths("simple",seed)[0].stat().st_size)
    for action in ("zero_shift","reverse_shift"):
        alternative=copy.copy(nets["propagate"])
        alternative.update=action
        nets[action]=alternative
    example=fields([dict(records("development")[0],start=0)],0,40)
    report=diagnostics(native,nets["propagate"],example)
    stem=f"{TAG}_{seed}"
    (R/(stem+"_audit.json")).write_text(json.dumps(dict(training=budget,verification=report),indent=2)+"\n")
    print(seed,report,flush=True)
    data=[]
    metrics=tracking_metrics(nets["propagate"].basis)
    for role,ds in (("source_selection",held),("development",dev)):
        panels=[("paired400",400)]
        if role=="development":
            panels.append(("long800",800))
        for panel,horizon in panels:
            cases=ds.cases(horizon,"dev")
            for arm,net in nets.items():
                results=evaluate(native,net,ds,cases,horizon,arm,extra_metrics=metrics)
                data.append(results.assign(dataset=role,panel=panel,seed=seed))
            print(role,panel,len(cases),flush=True)
    pd.concat(data,ignore_index=True).to_csv(R/(stem+"_windows.csv.gz"),index=False)
    with torch.inference_mode():
        timing_rows(native,seed,timing,example[:,:,:20].contiguous()).to_csv(R/(stem+"_runtime.csv"),index=False)
    summarize([seed],TAG,COMPARISONS)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("fit","score"))
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    native=Native()
    fit,held=partitions(Episodes("dipred","fit"))
    if args.phase=="fit":
        schedule=plan(fit,args.seed)
        for arm in ARMS:
            train(native,fit,held,schedule,arm,args.seed,MovingPatchState,paths)
    else:
        score(native,held,args.seed)
