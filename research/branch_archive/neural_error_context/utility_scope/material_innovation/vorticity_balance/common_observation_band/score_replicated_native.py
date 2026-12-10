"""Pair the fine-grid Native ablation by raw original and seed."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_band_state import STEPS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked

ROOT=Path(__file__).resolve().parent/"frequency_complement"
PAIR=("complement_native","no_explicit_native")
SEEDS=(42,7,109)
SOURCES=(ROOT/"native_diagnostic",ROOT/"native_7",ROOT/"native_109")


def run():
    roles=list(PAIR)
    cases=[]
    for src,seed in zip(SOURCES,SEEDS):
        data=checked(src,"physical_leads.csv.gz").query("arm in @roles")
        assert data.seed.eq(seed).all()
        cases.append(data)
    all_cases=pd.concat(cases,ignore_index=True)
    keys=["scope","fold","file","boundary","rate","lead","arm","checkpoint"]
    assert all_cases.groupby(keys).seed.nunique().eq(len(SEEDS)).all()
    output=ROOT/"native_repeat_score"
    output.mkdir(exist_ok=True)
    fit_scores(all_cases,[PAIR],STEPS).to_csv(output/"paired.csv",index=False)
    measures=pd.concat([fit_scores(batch,[PAIR],STEPS).assign(seed=seed) for batch,seed in zip(cases,SEEDS)])
    measures.to_csv(output/"seed_paired.csv",index=False)
    save_receipt(output,"receipt.json",code=sha_file(__file__),
                 inputs={p.name:sha_file(p/"receipt.json") for p in SOURCES},
                 seeds=list(SEEDS),fixed_anchor_uses_native=True,new_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
