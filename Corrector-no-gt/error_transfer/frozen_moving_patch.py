"""Freeze the candidate and mechanism controls before evaluating previously used historical work."""
import argparse
import json

import pandas as pd

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes, ROOT
from .moving_patch_state import ARMS, COMPARISONS, MovingPatchState, paths
from .reflected_residual_training import Reference
from .score_patch_tracking import summarize, tracking_metrics
from .score_signed_field import evaluate
from .train_signed_field import R, load, paths as simple_paths
from .train_source_patch_chart import load as load_chart, paths as chart_paths
import copy

TAG = "frozen_moving_patch"
MODELS = (*ARMS,"simple","source_spatial")
SEEDS = (42,7)
RECEIPT = R/(TAG+"_registration.json")


def fingerprints():
    tracked=("frozen_moving_patch.py","moving_patch_state.py","source_patch_chart.py","patch_coefficient_state.py",
             "score_patch_tracking.py","score_signed_field.py","local_pulse_credit.py","data.py",
             "results/patch_basis_capacity_42_basis.json")
    return {rel:sha(ROOT/rel) for rel in tracked}


def identity():
    test=json.loads(PROTOCOL.read_text())["records"]["test"]
    weights={}
    for seed in SEEDS:
        model_files={arm:paths(arm,seed)[0] for arm in ARMS}
        model_files.update(simple=simple_paths("simple",seed)[0],source_spatial=chart_paths("energy_spatial",seed)[0])
        for name,asset in model_files.items():
            weights[f"{name}_{seed}"]=sha(asset)
    return dict(backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),seeds=list(SEEDS),files=test,model_digests=weights,
                scorer=fingerprints(),start_indices=[0,400],horizons=[400,800],
                primary=dict(period=[21,200],metric="mse",reference="simple",candidate="propagate"),
                controls=list(MODELS)+["zero_shift","reverse_shift","no_corrector"],
                source_history="Original DiPred historical test group, previously used in other project comparisons. "
                               "The weights for this candidate and all matched controls were selected using source "
                               "Re only, then compared on the historical test after this registration.")


def freeze():
    with RECEIPT.open("x") as handle:
        json.dump(identity(),handle,indent=2)
        handle.write("\n")
    print("frozen",sha(RECEIPT),flush=True)


def score():
    manifest=json.loads(RECEIPT.read_text())
    assert manifest==identity()
    native=Native()
    ds=Episodes("dipred","test")
    for seed in SEEDS:
        nets={arm:load(arm,seed,MovingPatchState,paths)[0] for arm in ARMS}
        nets["simple"]=load("simple",seed)[0]
        nets["source_spatial"]=load_chart("energy_spatial",seed)[0]
        nets["no_corrector"]=Reference(None)
        for arm in ("zero_shift","reverse_shift"):
            alternate=copy.copy(nets["propagate"])
            alternate.update=arm
            nets[arm]=alternate
        assert set(manifest["controls"])==set(nets)
        metrics=tracking_metrics(nets["propagate"].basis)
        tables=[]
        for horizon in manifest["horizons"]:
            cases=ds.cases(horizon,"dev")
            panel="paired400" if horizon==400 else "long800"
            assert all(case["start"] in manifest["start_indices"] for case in cases)
            for arm,model in nets.items():
                result=evaluate(native,model,ds,cases,horizon,arm,extra_metrics=metrics)
                tables.append(result.assign(dataset="historical",panel=panel,seed=seed))
            print(seed,horizon,len(cases),"origins",flush=True)
        pd.concat(tables,ignore_index=True).to_csv(R/f"{TAG}_{seed}_windows.csv.gz",index=False)
    summarize(SEEDS,TAG,COMPARISONS)
    files=[R/f"{TAG}_{seed}_windows.csv.gz" for seed in SEEDS]
    receipt=dict(registration=sha(RECEIPT),outputs={f.name:sha(f) for f in files})
    (R/(TAG+"_verification.json")).write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("freeze","score"))
    args=parser.parse_args()
    if args.task=="freeze":
        freeze()
    else:
        score()
