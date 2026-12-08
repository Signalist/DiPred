"""Compare the truly aligned query with retrained norm-matched alternatives."""

import argparse
from pathlib import Path

import pandas as pd

from fit_phase import GZIP, save
from fit_query_controls import OUT as QUERY, ARMS as QUERY_ARMS
from fit_substitute import OUT as SUBSTITUTE, ARMS as SUBSTITUTE_ARMS
from crossfit_center import OUT as CROSSFIT, ARMS as CROSSFIT_ARMS
from kinematics_data import digest
from score_blend import file_view, read
from score_scalar import SCOPES, contrasts
from train_scalar import HERE, OUT as FIT

OUT=HERE/"query_scores"
CONTROL_ARMS=(*QUERY_ARMS,*SUBSTITUTE_ARMS,*[f"crossfit_{arm}" for arm in CROSSFIT_ARMS])


def run(scope):
    own, controls, receipts=[],[],{}
    for tag in range(4) if scope.startswith("source") else ("deployment",):
        paths=((QUERY,controls),(SUBSTITUTE,controls),(CROSSFIT,controls),(FIT,own))
        for parent,block in paths:
            folder=parent/"42"/str(tag)/scope
            block.append(read(folder,"physical_leads.csv.gz"))
            receipts[f"{folder.parent.parent.parent.name}/{tag}"]=digest(folder/"receipt.json")
    a=file_view(pd.concat(own,ignore_index=True)).assign(seed="mean_seed")
    b=file_view(pd.concat(controls,ignore_index=True)).drop(columns="seed")
    assert set(b.arm)==set(CONTROL_ARMS)
    compared=contrasts(a,b)
    keep=compared[compared.reference.isin(CONTROL_ARMS)]
    output=OUT/scope
    output.mkdir(parents=True,exist_ok=True)
    pd.concat((a,b.assign(seed="reference")),ignore_index=True).to_csv(output/"files.csv.gz",index=False,compression=GZIP)
    keep.to_csv(output/"paired.csv",index=False)
    save(output,identity=digest(Path(__file__)),scorer=digest(HERE/"score_scalar.py"),scope=scope,fits=receipts,seed=42,
         new_native_denoises=0,new_confirmation_opened=0)
    print(scope)
    print(keep.query('checkpoint==480 and rate=="pooled" and metric=="mse" and (arm=="native_signed" or (arm=="observed_motion" and reference=="crossfit_observed_motion"))')[
          ["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",choices=SCOPES,required=True)
    opt=parser.parse_args()
    run(opt.scope)
