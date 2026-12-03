"""Separate direct residual correction from changes in the base forecast along the feedback path."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .data import Episodes
from .moving_patch_state import MovingPatchState, paths as moving_paths
from .score_signed_field import evaluate
from .train_signed_field import R, load, partitions
from .train_source_patch_chart import TAG as REFERENCE_TAG, load as load_chart

TAG = "patch_feedback_split"


def errors(p,raw,y):
    axes=(1,2,3,4)
    residual=y-raw
    correction=p-raw
    raw_mse=residual.square().mean(axes)
    direct=(2*correction*residual-correction.square()).mean(axes)
    corrected=(y-p).square().mean(axes)
    torch.testing.assert_close(raw_mse-corrected,direct,atol=1.e-9,rtol=1.e-4)
    return dict(raw_on_policy=raw_mse,direct_gain=direct)


def run(seeds):
    native=Native()
    _,held=partitions(Episodes("dipred","fit"))
    development=Episodes("dipred","dev")
    data=[]
    for seed in seeds:
        base=pd.read_csv(R/f"{REFERENCE_TAG}_{seed}_windows.csv.gz").query('panel=="paired400" and arm=="no_corrector" and t<200')
        simple,simple_budget=load("simple",seed)
        previous,previous_budget=load_chart("energy_spatial",seed)
        moving,moving_budget=load("propagate",seed,MovingPatchState,moving_paths)
        instant,instant_budget=load("instant",seed,MovingPatchState,moving_paths)
        active=dict(simple=(simple,simple_budget),fixed_chart=(previous,previous_budget),
                    moving_chart=(moving,moving_budget),moving_instant=(instant,instant_budget))
        counts={}
        parts=[]
        for cohort,ds in (("source_selection",held),("development",development)):
            episodes=ds.cases(400,"dev")
            counts[cohort]={}
            original=base[base.dataset==cohort][["condition","file","origin","t","mse"]].rename(columns={"mse":"no_corrector_mse"})
            for method,(model,_) in active.items():
                results=evaluate(native,model,ds,episodes,200,method,extra_metrics=errors)
                results=results.merge(original,on=["condition","file","origin","t"],validate="one_to_one")
                assert len(results)==len(original)
                parts.append(results.assign(dataset=cohort,seed=seed,
                    feedback_gain=results.no_corrector_mse-results.raw_on_policy))
                counts[cohort][method]=len(episodes)*40
        data.extend(parts)
        asset={name:ledger["weight"] for name,(_,ledger) in active.items()}
        (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(dict(calls=counts,weights=asset),indent=2)+"\n")
    out=pd.concat(data,ignore_index=True)
    stem=TAG+"_"+"_".join(map(str,seeds))
    out.to_csv(R/(stem+"_windows.csv.gz"),index=False)
    variables=["mse","no_corrector_mse","direct_gain","feedback_gain"]
    short=out.query('t>=20').groupby(["dataset","condition","file","arm"])[variables].mean()
    summary=short.groupby(level=[0,1,3]).mean().groupby(level=[0,2]).mean()
    ref=summary.xs("simple",level="arm")
    for column in ("direct_gain","feedback_gain"):
        summary[column+"_vs_simple_pp"]=100*(summary[column]-ref[column])/ref.mse
    summary.to_csv(R/(stem+"_summary.csv"))
    print(summary.to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=(42,7))
    run(parser.parse_args().seeds)
