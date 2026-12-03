"""Check the registered gated recurrence on the documented external airfoil archive."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from flow import Native,sha
from .frozen_gated_patch import LOCK,SEEDS,registration as historical_registration
from .frozen_moving_patch_external import Archive,PREVIOUS,INPUTS,HORIZON
from .gated_patch_state import ARMS
from .moving_patch_state import MovingPatchState,paths as moving_paths
from .reflected_residual_training import Reference
from .score_gated_patch import COMPARISONS
from .score_patch_tracking import tracking_metrics
from .score_signed_field import evaluate
from .summarize_external_moving_patch import run as summarize
from .train_gated_patch import load
from .train_signed_field import R,load as load_model

TAG="frozen_gated_patch_external"
REGISTRY=R/(TAG+"_registration.json")
METHODS=(*ARMS,"simple","moving","no_corrector")


def plan():
    historical=json.loads(LOCK.read_text())
    assert historical==historical_registration()
    archive=json.loads(PREVIOUS.read_text())
    return dict(historical_freeze=sha(LOCK),archive=sha(PREVIOUS),input_hashes=sha(INPUTS),
                code=sha(Path(__file__)),arms=list(METHODS),files=[r["file"] for r in archive["cases"]],
                weights=historical["weights"],batch=1,horizon=HORIZON,period=[21,200],metric="mse",
                history="The 16 registered other airfoil records have been used in prior studies, "
                        "with no fitting or selection of these gated candidates on this cohort.")


def freeze():
    with REGISTRY.open("x") as handle:
        json.dump(plan(),handle,indent=2)
        handle.write("\n")
    print("registered external",sha(REGISTRY),flush=True)


def replay(native,model,ds,arm,metrics):
    return pd.concat([evaluate(native,model,ds,[r],HORIZON,arm,extra_metrics=metrics) for r in ds.rows],
                     ignore_index=True)


def score():
    spec=json.loads(REGISTRY.read_text())
    assert spec==plan()
    native=Native()
    data=Archive()
    assert {x["file"] for x in data.rows}==set(spec["files"])
    prior=pd.read_csv(R/"simple_res_external_long_windows.csv.gz").query('arm=="no_corrector" and t<@HORIZON')
    keys=["file","origin","t"]
    reference=prior.set_index(keys).mse.sort_index()
    results={}
    for seed in SEEDS:
        nets={arm:load(arm,seed)[0] for arm in ARMS}
        nets["simple"]=load_model("simple",seed)[0]
        nets["moving"]=load_model("propagate",seed,MovingPatchState,moving_paths)[0]
        metrics=tracking_metrics(nets["spatial"].basis)
        bare=replay(native,Reference(None),data,"no_corrector",metrics)
        native_mse=bare.set_index(keys).mse.sort_index()
        assert native_mse.index.equals(reference.index)
        np.testing.assert_allclose(native_mse,reference,rtol=1.e-5,atol=1.e-8)
        frames=[bare]
        for arm,model in nets.items():
            frames.append(replay(native,model,data,arm,metrics))
            print(seed,arm,len(frames[-1]),flush=True)
        table=pd.concat(frames,ignore_index=True).assign(dataset="external_archive",panel="long800",seed=seed)
        path=R/f"{TAG}_{seed}_windows.csv.gz"
        table.to_csv(path,index=False)
        results[path.name]=dict(sha256=sha(path),sample_denoiser_calls=len(table)*4,
                                largest_native_mse_difference=(native_mse-reference).abs().max())
    (R/(TAG+"_verification.json")).write_text(json.dumps(dict(registration=sha(REGISTRY),results=results),indent=2)+"\n")
    summarize(TAG,[pair for pair in COMPARISONS if set(pair).issubset(METHODS)])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("freeze","score"))
    args=parser.parse_args()
    if args.task=="freeze":
        freeze()
    else:
        score()
