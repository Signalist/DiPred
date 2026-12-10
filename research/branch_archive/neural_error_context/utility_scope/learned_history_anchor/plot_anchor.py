"""Plot all measured 20-frame MSE points with matched Native reference curves."""

import pandas as pd
from PIL import Image

from analyze_alignment import render
from fit_anchor import HERE, OUT as FIT, SEEDS
from fit_phase import save
from fit_second_query import OUT as QUERY
from kinematics_data import digest
from plot_clock import native_curves
from replay_sim import OUT as SIM
from score_anchor import read

OUT=HERE/"curves"
LABELS={"native":"Native DiPred","history_learned":"Learned pure history",
        "equal_learned":"Equal strong combination","observation_only":"Second observation-only correction",
        "native_free":"Native-conditioned free action","scalar_mix":"Native-conditioned scalar",
        "scaled_history_pair_free":"History direction + Native amplitude",
        "history_pair_free":"Two-history free action","native_free_motion":"Native free action with motion"}


def real_curves(name,raw):
    raw=raw[(raw.checkpoint==480)&raw.arm.isin(LABELS)]
    key=["domain","panel","arm","lead"]
    first=raw.groupby([*key,"file","rate","seed"]).mse.mean()
    assert first.groupby(level=list(range(6))).size().eq(len(SEEDS)).all()
    d=first.groupby(level=list(range(6))).mean()
    rates=d.groupby(level=[0,1,2,3,5]).mean().rename("mse").reset_index().assign(rate=lambda p:p.rate.astype(str))
    pooled=d.groupby(level=list(range(5))).mean().groupby(level=list(range(4))).mean().rename("mse").reset_index().assign(rate="pooled")
    return pd.concat((rates,pooled),ignore_index=True).assign(scope=name)


def archived_simulation():
    f=read(SIM/"results","physical_leads.csv.gz")
    v=f[(f.checkpoint==480)&f.arm.eq("native")]
    return real_curves("simulation",v)


def main():
    OUT.mkdir(exist_ok=True)
    curves=[]
    for scope in ["development","simulation"]:
        books=[]
        for seed in SEEDS:
            for root in (FIT,QUERY):
                books.append(read(root/str(seed)/"deployment"/scope,"physical_leads.csv.gz"))
        curves.append(real_curves(scope,pd.concat(books,ignore_index=True)))
    table=pd.concat((*curves,archived_simulation(),native_curves().assign(scope="development")),ignore_index=True)
    table.to_csv(OUT/"actual_leads.csv",index=False)
    assert not table.duplicated(["scope","domain","panel","arm","lead","rate"]).any()
    rendered=0
    for (scope,domain,panel,rate),r in table.groupby(["scope","domain","panel","rate"]):
        if rate!="pooled" and domain!="numerical_cylinder":
            continue
        q=r.pivot(index="lead",columns="arm",values="mse")
        assert q.index.to_list()==list(range(1,21))
        if "native" in q:
            render(q,{k:v for k,v in LABELS.items() if k in q},OUT/f"{scope}_{domain}_{panel}_{rate}")
            rendered+=2
    images=list(OUT.glob("*.png"))
    assert len(images)==rendered
    for p in images:
        with Image.open(p) as f:
            assert f.size==(1500,600)
    save(OUT,code=digest(HERE/"plot_anchor.py"),seeds=list(SEEDS),plots=rendered,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    main()
