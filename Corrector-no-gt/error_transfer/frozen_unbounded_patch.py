"""Test the coefficient range change on the historical group after freezing its weights."""
import argparse
import copy
import json
from pathlib import Path

import pandas as pd

from flow import CHECKPOINT,PROTOCOL,Native,sha
from .data import Episodes
from .frozen_gated_patch import TAG as PREVIOUS
from .score_patch_tracking import summarize,tracking_metrics
from .score_signed_field import evaluate
from .train_signed_field import R,load as load_model
from .unbounded_patch_state import ARMS,COMPARISONS,UnboundedPatchState,paths

TAG="frozen_unbounded_patch"
SEEDS=(42,7)
LOCK=R/(TAG+"_registration.json")


def spec():
    registry=json.loads((R/f"{PREVIOUS}_verification.json").read_text())
    inputs={name:sha(R/name) for name in registry["results"]}
    assert all(check==registry["results"][name]["sha256"] for name,check in inputs.items())
    weights={str(seed):{arm:sha(paths(arm,seed)[0]) for arm in ARMS} for seed in SEEDS}
    return dict(backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),old_windows=inputs,
                controls=["wide_simple","simple","spatial","instant","moving","no_corrector"],
                weights=weights,seeds=list(SEEDS),code=sha(Path(__file__)),horizons=[400,800],batch=4,
                prior_use="The historical group has been used by other methods. The coefficient range change "
                          "was motivated by a different external archive. Source fitting and selection for "
                          "these weights did not use this historical group.")


def freeze():
    with LOCK.open("x") as handle:
        json.dump(spec(),handle,indent=2)
        handle.write("\n")
    print("registered",sha(LOCK),flush=True)


def score():
    registration=json.loads(LOCK.read_text())
    assert registration==spec()
    native=Native()
    held=Episodes("dipred","test")
    output={}
    for seed in SEEDS:
        active={arm:load_model(arm,seed,UnboundedPatchState,paths)[0] for arm in ARMS}
        alternate=copy.deepcopy(active["free_spatial"])
        alternate.cell.bound=True
        active["free_reclipped"]=alternate
        metrics=tracking_metrics(active["free_spatial"].basis)
        old_path=R/f"{PREVIOUS}_{seed}_windows.csv.gz"
        base=pd.read_csv(old_path)
        base=base[base.arm.isin(registration["controls"])].copy()
        base["arm"]=base["arm"].replace({"spatial":"bounded_spatial","instant":"bounded_instant"})
        result=[]
        for horizon in registration["horizons"]:
            cases=held.cases(horizon,"dev")
            panel="paired400" if horizon==400 else "long800"
            anchors=base[(base.panel==panel)&(base.arm=="no_corrector")]
            assert len(anchors)==len(cases)*horizon//20
            assert set(zip(anchors.file,anchors.origin))=={(case["file"],case["start"]) for case in cases}
            for arm,model in active.items():
                windows=evaluate(native,model,held,cases,horizon,arm,extra_metrics=metrics)
                result.append(windows.assign(dataset="historical",panel=panel,seed=seed))
            print(seed,horizon,len(cases),flush=True)
        new=pd.concat(result,ignore_index=True)
        table=pd.concat([new,base],ignore_index=True)
        path=R/f"{TAG}_{seed}_windows.csv.gz"
        table.to_csv(path,index=False)
        output[path.name]=dict(sha256=sha(path),new_sample_denoiser_calls=4*len(new))
    summarize(SEEDS,TAG,COMPARISONS)
    (R/(TAG+"_verification.json")).write_text(json.dumps(dict(registration=sha(LOCK),results=output),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("freeze","score"))
    args=parser.parse_args()
    if args.task=="freeze":
        freeze()
    else:
        score()
