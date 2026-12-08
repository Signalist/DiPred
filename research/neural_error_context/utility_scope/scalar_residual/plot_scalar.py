"""Plot actual 20-lead risk and Native-relative improvement."""

from pathlib import Path

import pandas as pd
from PIL import Image

from analyze_alignment import render
from fit_phase import save
from kinematics_data import digest
from score_blend import read
from train_scalar import HERE, OUT as FIT, SEEDS

OUT=HERE/"curves"
PRIOR=HERE.parent/"learned_history_anchor"/"curves"
LABELS={
    "native":"Native DiPred",
    "frozen_scalar":"Frozen scalar point",
    "observed_signed":"Observation-only signed correction",
    "observed_motion":"Observation-only motion correction",
    "native_signed":"Native-conditioned field correction",
    "observed_free":"Unprojected observation-only correction",
    "scaled_history_pair_free":"Matched two-history correction",
    "equal_learned":"Equal learned forecast combination",
}


def curves(scope):
    raw=pd.concat([read(FIT/str(seed)/"deployment"/scope,"physical_leads.csv.gz") for seed in SEEDS],ignore_index=True)
    raw=raw[(raw.checkpoint==480)&raw.arm.isin(LABELS)]
    keys=["domain","panel","arm","lead"]
    f=raw.groupby([*keys,"file","rate","seed"]).mse.mean()
    assert f.groupby(level=list(range(6))).size().eq(len(SEEDS)).all()
    seeds=f.groupby(level=list(range(6))).mean()
    rates=seeds.groupby(level=[0,1,2,3,5]).mean().rename("mse").reset_index().assign(rate=lambda q:q.rate.astype(str))
    pooled=seeds.groupby(level=list(range(5))).mean().groupby(level=list(range(4))).mean().rename("mse").reset_index().assign(rate="pooled")
    return pd.concat((rates,pooled),ignore_index=True).assign(scope=scope)


def run():
    OUT.mkdir(exist_ok=True)
    past=read(PRIOR,"actual_leads.csv")
    past=past[past.arm.isin(("native","scaled_history_pair_free","equal_learned"))].assign(rate=lambda q:q.rate.astype(str))
    real=pd.concat((curves("development"),curves("simulation"),past),ignore_index=True)
    ids=["scope","domain","panel","rate"]
    assert not real.duplicated([*ids,"arm","lead"]).any()
    real.to_csv(OUT/"actual_leads.csv",index=False)
    total=0
    for values,a in real.groupby(ids):
        if values[-1]!="pooled" and values[1]!="numerical_cylinder":
            continue
        risk=a.pivot(index="lead",columns="arm",values="mse")
        assert list(risk.index)==list(range(1,21))
        if "native" not in risk:
            continue
        render(risk,{k:v for k,v in LABELS.items() if k in risk},OUT/"_".join(values))
        total+=2
    png=list(OUT.glob("*.png"))
    assert len(png)==total==36
    for file in png:
        with Image.open(file) as image:
            assert image.size==(1500,600)
    save(OUT,make=digest(Path(__file__)),prior_curve=digest(PRIOR/"receipt.json"),plots=total,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
