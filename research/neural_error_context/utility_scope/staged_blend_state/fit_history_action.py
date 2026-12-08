"""Fit the same signed action with a fully observed-only endpoint and information."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from blend_data import HERE, load_issued
from blend_state_model import build
from fit_blend import OUT as MAIN
from fit_blend import SEEDS, STEPS, constants, draws, fit_one, score_one
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from audit_coverage import write
from kinematics_data import digest

OUT=HERE/"history_action"
NAME="history_signed"


def history_batch(raw):
    return build(dict({k:raw[k] for k in ("x","h","signed","motion","rate")}, n=raw["h"]))


def run(seeds, external):
    rows,raw,stamp=load_issued("source")
    source=history_batch(raw)
    fixed=build(raw)
    y=raw["y"].cuda()
    if external:
        score_rows, score_raw, score_stamp=load_issued("development")
        score_data=history_batch(score_raw)
        score_truth=score_raw["y"].cuda()
    OUT.mkdir(exist_ok=True)
    for seed in seeds:
        base=OUT/str(seed)
        base.mkdir(exist_ok=True)
        for fold in (["deployment"] if external else range(4)):
            fit_rows=np.arange(len(rows)) if external else np.flatnonzero(rows.fold.ne(fold))
            if not external:
                score_rows, score_data, score_stamp, score_truth=rows,source,stamp,y
            ids=np.arange(len(score_rows)) if external else np.flatnonzero(rows.fold.eq(fold))
            folder=base/str(fold)
            folder.mkdir(exist_ok=True)
            schedule=draws(rows,fit_rows,seed)
            scale,risk=constants(rows,fixed,y,fit_rows)
            main=MAIN/str(seed)/str(fold)
            known=main/"definition.json"
            # Both commands can run concurrently; check the other fit wherever it exists.
            if known.exists():
                prior=pd.read_csv(main/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
                assert np.array_equal(schedule,prior)
            pd.DataFrame(dict(step=np.repeat(np.arange(1,len(schedule)+1),8),source_index=schedule.flatten())).to_csv(
                folder/"draws.csv.gz",index=False,compression=GZIP)
            spec=folder/"definition.json"
            write(spec,dict(code=digest(Path(__file__)),model=digest(HERE/"blend_state_model.py"),
                            protocol=digest(HERE/"HISTORY_CONTROL.md"),source=stamp,seed=seed,fold=fold,
                            schedule=digest(folder/"draws.csv.gz"),normalization=risk,endpoint="history_scalar",
                            native_inputs=False))
            trained=folder/"fit"
            fit_one(trained,source,y,scale,schedule,"signed",seed,digest(spec))
            raw_out,actions=[],[]
            for step in STEPS:
                score_one(raw_out,actions,score_rows,score_data,score_truth,ids,"signed",step,seed,trained)
            pd.DataFrame(raw_out).assign(arm=NAME).to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
            pd.concat(actions,ignore_index=True).assign(arm=NAME).to_csv(folder/"actions.csv.gz",index=False,compression=GZIP)
            save(folder,fit=digest(trained/"receipt.json"),definition=digest(spec),evaluated=score_stamp,
                 seed=seed,fold=fold,updates=len(schedule),new_native_denoises=0,new_confirmation_opened=0)
            print(seed,fold,NAME,"complete",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",nargs="+",choices=SEEDS,type=int,default=list(SEEDS))
    cli.add_argument("--deployment",action="store_true")
    a=cli.parse_args()
    setup()
    run(a.seeds,a.deployment)
