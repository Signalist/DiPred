"""Match the previous risk and readout references case by case."""

from pathlib import Path

import numpy as np
import pandas as pd

from fit_projected_gradient import HERE, OUT as FIT, SEED
from fit_phase import GZIP, save
from kinematics_data import digest
from score_blend import KEYS, read
from score_mixed_piv import group_intervals
from fit_risk_scale import OUT as RISK
from score_risk_scale import SCOPES
from score_split_state import book, comparisons

OUT=HERE/"scores"


def compare(scope,folds):
    parts, hashes = [], {}
    units=["input_sha256","file","checkpoint","arm","lead"]
    shared=("frozen_split","domain_risk","numeric_only")
    for fold in folds:
        here=FIT/str(fold)/scope
        previous=RISK/str(fold)/scope
        current=read(here,"physical_leads.csv.gz")
        original=read(previous,"physical_leads.csv.gz")
        a=current[current.arm.isin(shared)]
        b=original[original.arm.isin(shared)]
        match=a.merge(b,on=units,validate="one_to_one",suffixes=("","_old"))
        assert len(match)==len(a)==len(b)
        np.testing.assert_allclose(match.mse,match.mse_old,rtol=2e-6,atol=2e-9)
        parts.extend((current,original[original.arm.eq("physical_common")]))
        hashes[str(fold)]=(digest(here/"receipt.json"),digest(previous/"receipt.json"))
    raw=pd.concat(parts,ignore_index=True)
    assert not raw.duplicated(units).any()
    per_file=book(raw,(SEED,))
    old=pd.DataFrame(columns=KEYS)
    result=comparisons(per_file,old,checks={"projected_gradient":(*shared,"physical_common")})
    if scope.startswith("measured"):
        result=group_intervals(result,per_file,old,raw)
    path=OUT/scope
    path.mkdir(exist_ok=True,parents=True)
    per_file.to_csv(path/"files.csv.gz",index=False,compression=GZIP)
    result.to_csv(path/"paired.csv",index=False)
    save(path,scope=scope,seed=SEED,score_inputs=hashes,code=digest(Path(__file__)),
         new_native_denoises=0,new_confirmation_opened=0)
    print(scope,flush=True)
    print(result.query('checkpoint==1440 and rate=="pooled" and seed=="mean_seed" and metric=="mse"')[[
        "domain","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    for scope,folds in SCOPES.items():
        compare(scope,folds)
