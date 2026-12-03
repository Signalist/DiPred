"""Verify the gated spatial recurrence against frozen matched historical controls."""
import argparse
import copy
import json

import pandas as pd

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes, ROOT
from .gated_patch_state import ARMS
from .moving_patch_state import MovingPatchState, paths as moving_paths
from .reflected_residual_training import Reference
from .score_gated_patch import COMPARISONS
from .score_patch_tracking import summarize, tracking_metrics
from .score_signed_field import evaluate
from .train_gated_patch import load, paths
from .train_signed_field import R, load as load_model, paths as simple_paths

TAG="frozen_gated_patch"
SEEDS=(42,7)
LOCK=R/(TAG+"_registration.json")


def registration():
    files=json.loads(PROTOCOL.read_text())["records"]["test"]
    scripts=("frozen_gated_patch.py","gated_patch_state.py","score_gated_patch.py","score_patch_tracking.py",
             "score_signed_field.py","data.py","local_pulse_credit.py","results/patch_basis_capacity_42_basis.json")
    weights={}
    for seed in SEEDS:
        choices={arm:paths(arm,seed)[0] for arm in ARMS}
        choices.update(simple=simple_paths("simple",seed)[0],moving=moving_paths("propagate",seed)[0])
        weights[str(seed)]={arm:sha(path) for arm,path in choices.items()}
    return dict(backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),files=files,seeds=list(SEEDS),weights=weights,
                code={name:sha(ROOT/name) for name in scripts},origin_indices=[0,400],horizons=[400,800],
                arms=[*ARMS,"same_point","same_instant","simple","moving","no_corrector"],
                main_period=[21,200],main_metric="mse",
                history="Previously used original DiPred historical test. No candidate or matched control trained "
                        "on this group. All candidate selection used source files and held source Reynolds groups.")


def freeze():
    with LOCK.open("x") as handle:
        json.dump(registration(),handle,indent=2)
        handle.write("\n")
    print("registered",sha(LOCK),flush=True)


def evaluate_frozen():
    spec=json.loads(LOCK.read_text())
    assert spec==registration()
    result={}
    data=Episodes("dipred","test")
    native=Native()
    for seed in SEEDS:
        models={arm:load(arm,seed)[0] for arm in ARMS}
        models["simple"]=load_model("simple",seed)[0]
        models["moving"]=load_model("propagate",seed,MovingPatchState,moving_paths)[0]
        models["no_corrector"]=Reference(None)
        for mode in ("point","instant"):
            substitute=copy.copy(models["spatial"])
            substitute.arm=mode
            models["same_"+mode]=substitute
        assert set(models)==set(spec["arms"])
        stats=tracking_metrics(models["spatial"].basis)
        output=[]
        for horizon in spec["horizons"]:
            cases=data.cases(horizon,"dev")
            panel="paired400" if horizon==400 else "long800"
            assert all(r["start"] in spec["origin_indices"] for r in cases)
            for arm,model in models.items():
                window=evaluate(native,model,data,cases,horizon,arm,extra_metrics=stats)
                output.append(window.assign(dataset="historical",panel=panel,seed=seed))
            print(seed,horizon,len(cases),flush=True)
        path=R/f"{TAG}_{seed}_windows.csv.gz"
        table=pd.concat(output,ignore_index=True)
        table.to_csv(path,index=False)
        result[path.name]=dict(sha256=sha(path),sample_denoiser_calls=4*len(table))
    summarize(SEEDS,TAG,COMPARISONS)
    (R/(TAG+"_verification.json")).write_text(json.dumps(dict(registration=sha(LOCK),results=result),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("freeze","score"))
    args=parser.parse_args()
    if args.task=="freeze":
        freeze()
    else:
        evaluate_frozen()
