"""Render all actual physical leads and the relative-Native correction rate."""

import pandas as pd
from PIL import Image

from analyze_alignment import render
from blend_data import HERE
from fit_blend import OUT as FIT, SEEDS
from fit_history_action import OUT as HISTORY
from fit_phase import save
from kinematics_data import digest
from plot_clock import native_curves
from replay_sim import OUT as SIM
from score_blend import read

OUT=HERE/"curves"
LABELS={"native":"Native DiPred","native_staged":"Frozen Native endpoint","history":"Frozen history endpoint",
        "history_signed":"Learned pure history","fixed_blend":"Fixed half blend","scalar":"Learned leadwise mixture",
        "signed":"Signed residual","motion":"Equal-energy motion"}


def real_leads(name,raw):
    raw=raw[(raw.checkpoint==480)&raw.arm.isin(LABELS)]
    key=["domain","panel","arm","lead"]
    by=raw.groupby([*key,"file","rate","seed"]).mse.mean()
    assert by.groupby(level=list(range(6))).size().eq(len(SEEDS)).all()
    by=by.groupby(level=list(range(6))).mean()
    rates=by.groupby(level=[0,1,2,3,5]).mean().rename("mse").reset_index().assign(rate=lambda p:p.rate.astype(str))
    pooled=by.groupby(level=list(range(5))).mean().groupby(level=list(range(4))).mean().rename("mse").reset_index().assign(rate="pooled")
    return pd.concat((rates,pooled),ignore_index=True).assign(scope=name)


def main():
    OUT.mkdir(exist_ok=True)
    records=[]
    for seed in SEEDS:
        records.append(read(FIT/str(seed)/"deployment","physical_leads.csv.gz"))
        records.append(read(HISTORY/str(seed)/"deployment","physical_leads.csv.gz"))
    known=real_leads("development",pd.concat(records,ignore_index=True))
    known=pd.concat((known,native_curves().assign(scope="development")),ignore_index=True)
    actual=real_leads("simulation",read(SIM/"results","physical_leads.csv.gz"))
    table=pd.concat((known,actual),ignore_index=True)
    table.to_csv(OUT/"all_leads.csv",index=False)
    rendered=0
    for (scope,d,p,rate),r in table.groupby(["scope","domain","panel","rate"]):
        if rate!="pooled" and d!="numerical_cylinder":
            continue
        ptable=r.pivot(index="lead",columns="arm",values="mse")
        assert ptable.index.to_list()==list(range(1,21))
        if "native" in ptable:
            render(ptable,{k:v for k,v in LABELS.items() if k in ptable},OUT/f"{scope}_{d}_{p}_{rate}")
            rendered+=2
    for p in OUT.glob("*.png"):
        with Image.open(p) as f:
            assert f.size==(1500,600)
    assert len(list(OUT.glob("*.png")))==rendered
    save(OUT,code=digest(HERE/"plot_state.py"),n_plots=rendered,seeds=list(SEEDS),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    main()
