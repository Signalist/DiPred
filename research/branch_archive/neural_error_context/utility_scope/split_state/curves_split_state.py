"""Render actual measured 20-step risks for the new frozen-anchor models."""

from pathlib import Path

import pandas as pd
from PIL import Image

from analyze_alignment import render
from fit_phase import save
from fit_split_state import HERE, SEEDS
from kinematics_data import digest
from score_blend import read
from score_split_state import rows_scope

OUT=HERE/"curves"
PRIOR=HERE.parent/"scalar_residual"/"curves"
LABELS={"native":"Native DiPred","frozen_split":"Frozen strong split","parallel_native":"Parallel, Native query",
        "one_native":"One state, Native query","four_native":"Four states, Native query",
        "parallel_history":"Parallel, matched history query","four_history":"Four states, matched history query"}


def actual(scope):
    raw,_=rows_scope(scope,SEEDS)
    raw=raw[(raw.checkpoint==480)&raw.arm.isin(LABELS)]
    keys=["domain","panel","arm","lead"]
    f=raw.groupby([*keys,"file","rate","seed"]).mse.mean()
    assert f.groupby(level=list(range(6))).size().eq(len(SEEDS)).all()
    q=f.groupby(level=list(range(6))).mean()
    rate=q.groupby(level=[0,1,2,3,5]).mean().rename("mse").reset_index().assign(rate=lambda d:d.rate.astype(str))
    pooled=q.groupby(level=list(range(5))).mean().groupby(level=list(range(4))).mean().rename("mse").reset_index().assign(rate="pooled")
    return pd.concat((rate,pooled),ignore_index=True).assign(scope=scope)


def run():
    OUT.mkdir(exist_ok=True)
    native=read(PRIOR,"actual_leads.csv").query('arm=="native"')
    real=pd.concat((actual("development"),actual("simulation"),native),ignore_index=True)
    real.to_csv(OUT/"actual_leads.csv",index=False)
    total=0
    keys=["scope","domain","panel","rate"]
    assert not real.duplicated([*keys,"arm","lead"]).any()
    for row,p in real.groupby(keys):
        if row[-1]!="pooled" and row[1]!="numerical_cylinder":
            continue
        risk=p.pivot(index="lead",columns="arm",values="mse")
        assert list(risk.index)==list(range(1,21))
        if "native" in risk:
            render(risk,{name:label for name,label in LABELS.items() if name in risk},OUT/"_".join(row))
            total+=2
    png=list(OUT.glob("*.png"))
    assert len(png)==total==36
    for p in png:
        with Image.open(p) as f:
            assert f.size==(1500,600),p
    save(OUT,scorer=digest(Path(__file__)),native_curve=digest(PRIOR/"receipt.json"),plots=total,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
