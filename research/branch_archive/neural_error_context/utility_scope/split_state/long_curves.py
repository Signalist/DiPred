"""Render the two matched optimization budgets using actual 20-lead risks."""

from pathlib import Path

import pandas as pd
from PIL import Image

from analyze_alignment import render
from fit_phase import save
from kinematics_data import digest
from long_state_budget import OUT as FIT, SEEDS
from score_blend import read
from split_state_data import FROZEN

HERE=Path(__file__).resolve().parent
OUT=HERE/"long_curves"
NAMES={"native":"Native DiPred","frozen_split":"Frozen strong split",
       "parallel_native_480":"Parallel, 480 updates","one_native_480":"One state, 480 updates",
       "parallel_native_1440":"Parallel, 1440 updates","one_native_1440":"One state, 1440 updates"}


def run():
    OUT.mkdir(exist_ok=True)
    ordinary=HERE/"curves"
    native=read(ordinary,"actual_leads.csv").query('arm=="native" and rate=="pooled"')
    books=[]
    for scope in ("development","simulation"):
        data=pd.concat([read(FIT/str(seed)/"deployment"/scope,"physical_leads.csv.gz") for seed in SEEDS],ignore_index=True)
        raw=data[data.checkpoint.isin((480,1440)) & ~(data.arm.eq("frozen_split")&data.checkpoint.ne(480))].copy()
        raw["arm"]=raw.arm.where(raw.arm.eq("frozen_split"),raw.arm+"_"+raw.checkpoint.astype(str))
        keys=["domain","panel","arm","lead"]
        file=raw.groupby([*keys,"seed","file","rate"]).mse.mean().groupby(level=list(range(6))).mean()
        risks=file.groupby(level=list(range(4))).mean().rename("mse").reset_index()
        books.append(risks.assign(scope=scope,rate="pooled"))
    curves=pd.concat((*books,native),ignore_index=True)
    curves.to_csv(OUT/"actual_leads.csv",index=False)
    total=0
    for key,f in curves.groupby(["scope","domain","panel"]):
        p=f.pivot(index="lead",columns="arm",values="mse")
        assert list(p.index)==list(range(1,21))
        if "native" in p:
            render(p,{k:n for k,n in NAMES.items() if k in p},OUT/"_".join(key))
            total+=2
    figs=list(OUT.glob("*.png"))
    assert len(figs)==total==28
    for fig in figs:
        with Image.open(fig) as im:
            assert im.size==(1500,600),fig
    save(OUT,code=digest(Path(__file__)),seeds=list(SEEDS),plots=total,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
