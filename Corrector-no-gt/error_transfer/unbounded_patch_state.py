"""Separate the signed coefficient range from the bounded hidden state."""
import argparse
import copy

import pandas as pd
import torch

from flow import Native
from .data import Episodes, ROOT
from .gated_patch_state import GatedPatchState,GatedTransition,STATE
from .moving_patch_state import MovingPatchState,paths as moving_paths
from .patch_coefficient_state import RANK
from .reflected_residual_training import Reference
from .score_patch_tracking import summarize,tracking_metrics
from .score_signed_field import evaluate
from .train_gated_patch import load as load_bounded
from .train_signed_field import R,load as load_model,partitions,plan,train

TAG="unbounded_patch_state"
ARMS=("free_spatial","free_instant")
COMPARISONS=(("free_spatial","wide_simple"),("free_spatial","simple"),("free_spatial","free_instant"),
             ("free_spatial","bounded_spatial"),("free_instant","bounded_instant"),("free_spatial","moving"),
             ("free_spatial","free_reclipped"),("free_spatial","no_corrector"))


class UnboundedTransition(GatedTransition):
    def __init__(self):
        super().__init__()
        self.bound=False

    def forward(self,current,previous,mode):
        if mode=="instant":
            previous=current
        elif mode!="spatial":
            raise ValueError(mode)
        keep,reset=self.gates(torch.cat((current,previous),1)).sigmoid().chunk(2,1)
        raw=self.proposal(torch.cat((current,reset*previous),1))
        signed,latent=raw.split((RANK,STATE-RANK),dim=1)
        if self.bound:
            signed=signed.tanh()
        estimate=torch.cat((signed,latent.tanh()),dim=1)
        return keep*previous+(1.-keep)*estimate


class UnboundedPatchState(GatedPatchState):
    def __init__(self,arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(arm[5:])
        original=self.cell
        with torch.random.fork_rng(devices=[]):
            self.cell=UnboundedTransition()
        self.cell.load_state_dict(original.state_dict())


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),R/(stem+"_curve.csv")


def score(seed,native,held):
    dev=Episodes("dipred","dev")
    active={}
    for arm in ARMS:
        active[arm],_=load_model(arm,seed,UnboundedPatchState,paths)
    reclipped=copy.deepcopy(active["free_spatial"])
    reclipped.cell.bound=True
    active["free_reclipped"]=reclipped
    for arm in ("spatial","instant","wide_simple"):
        net,_=load_bounded(arm,seed)
        active[arm if arm=="wide_simple" else "bounded_"+arm]=net
    active["simple"]=load_model("simple",seed)[0]
    active["moving"]=load_model("propagate",seed,MovingPatchState,moving_paths)[0]
    active["no_corrector"]=Reference(None)
    metrics=tracking_metrics(active["free_spatial"].basis)
    output=[]
    for role,ds in (("source_selection",held),("development",dev)):
        panels=[("paired400",400)]
        if role=="development":
            panels.append(("long800",800))
        for panel,horizon in panels:
            cases=ds.cases(horizon,"dev")
            for arm,net in active.items():
                result=evaluate(native,net,ds,cases,horizon,arm,extra_metrics=metrics)
                output.append(result.assign(dataset=role,panel=panel,seed=seed))
            print(role,panel,len(cases),flush=True)
    pd.concat(output,ignore_index=True).to_csv(R/f"{TAG}_{seed}_windows.csv.gz",index=False)
    summarize([seed],TAG,COMPARISONS)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("fit","score"))
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    native=Native()
    fit,held=partitions(Episodes("dipred","fit"))
    if args.task=="score":
        score(args.seed,native,held)
    else:
        schedule=plan(fit,args.seed)
        for arm in ARMS:
            train(native,fit,held,schedule,arm,args.seed,UnboundedPatchState,paths)
