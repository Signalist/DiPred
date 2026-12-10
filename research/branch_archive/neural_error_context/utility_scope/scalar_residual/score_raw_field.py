"""Pair Native direction substitutes with the actual strongest issued competitors."""

from pathlib import Path

import numpy as np
import pandas as pd

from audit_exact_originals import draws, interval
from fit_phase import save
from kinematics_data import digest
from score_blend import PAIRED, read
from score_query_controls import OUT as CONTROLS
from score_scalar import OUT as PRIOR, SCOPES
from train_scalar import HERE

OUT=HERE/"raw_direction_scores"
REFS=("native_signed","history_twin_direction","frozen_scalar","norm_matched_observed_outside","observed_outside",
      "prior_signed","native_free","simple","simple_refit","direct","fforma12")


def run(scope):
    a=read(CONTROLS/scope,"files.csv.gz").query('checkpoint==480 and rate=="pooled"')
    b=read(PRIOR/scope,"files.csv.gz").query('checkpoint==480 and rate=="pooled" and seed=="reference"')
    f=pd.concat((a,b),ignore_index=True)
    rng=np.random.default_rng(1874)
    records, exact=[],{}
    for keys,q in f.groupby(["domain","panel"]):
        p={k:v.set_index("file").sort_index() for k,v in q.groupby("arm")}
        raw=p["raw_native_direction"]
        n=len(raw)
        boot=rng.integers(0,n,size=(6000,n))
        if 3<=n<=10 and n not in exact:
            exact[n]=draws(n)
        for name in REFS:
            if name not in p or not p[name].index.equals(raw.index):
                continue
            v=p[name]
            for k in PAIRED:
                a,b=raw[k].to_numpy(),v[k].to_numpy()
                if not np.isfinite(b).all() or b.mean()<=0:
                    continue
                if n in exact:
                    lower,upper=interval(a,b,*exact[n])
                else:
                    lower,upper=np.quantile(100*(1-a[boot].mean(axis=1)/b[boot].mean(axis=1)),[.025,.975])
                records.append(dict(domain=keys[0],panel=keys[1],reference=name,metric=k,files=n,
                                    candidate_mse=a.mean(),reference_mse=b.mean(),effect_pct=100*(1-a.mean()/b.mean()),
                                    group_lo=lower,group_hi=upper))
    output=OUT/scope
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(output/"paired.csv",index=False)
    save(output,source=digest(CONTROLS/scope/"receipt.json"),reference=digest(PRIOR/scope/"receipt.json"),
         code=digest(Path(__file__)),seed=42,scope=scope,new_confirmation_opened=0,new_native_denoises=0)


if __name__=="__main__":
    for name in SCOPES:
        run(name)
