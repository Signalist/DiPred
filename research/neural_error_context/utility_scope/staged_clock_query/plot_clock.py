"""Render actual full-20 lead curves and the ten exact common physical lead scores."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from analyze_alignment import render
from fit_phase import save, trusted
from kinematics_data import digest

from fit_coverage import BASE, OUT as WIDE, SEED
from fit_history_clock import HISTORY_CLOCK, OUT as HISTORY_CLOCK_FIT
from fit_observed_query import NATURAL, OUT as OBSERVED
from fit_training_clock import ACTUAL, MIRROR, ORDER, OUT as NATIVE_CLOCK_FIT
from fit_wide_history import HIST_BASE, OUT as WIDE_HISTORY
from repeat_coverage import OUT as FITTED
from score_coverage import OLD_EVAL, OTHER
from score_fixed_blend import BLEND, FROZEN, OUT as BLENDS
from score_replication import SEEDS, load

HERE=Path(__file__).resolve().parent
OUT=HERE/"curves"
NAMES={"native":"Native DiPred",BASE:"Native-aware first + scalar",HIST_BASE:"History first + scalar",
       ACTUAL:"Original widened source",NATURAL:"Observed temporal query",
       ORDER[1]:"Fine-clock Native", ORDER[2]:"Coarse-clock Native",
       MIRROR[2]:"Coarse-clock Native, reflected", HISTORY_CLOCK[2]:"Coarse-clock history",
       BLEND:"Fixed half blend, coarse continuation", FROZEN:"Fixed half blend, frozen points"}


def native_curves():
    trusted(OLD_EVAL,"curves.csv")
    prior=pd.read_csv(OLD_EVAL/"curves.csv",dtype={"rate":str}).query('arm=="native"')
    prior["panel"]=prior.domain
    assert set(prior.rate)=={"1","2"}
    pooled=prior.groupby(["domain","panel","arm","lead"]).mse.mean().reset_index().assign(rate="pooled")
    trusted(OTHER,"curves.csv")
    current=pd.read_csv(OTHER/"curves.csv").query('arm=="native"').assign(rate="pooled")
    return pd.concat((prior,pooled,current),ignore_index=True)[["domain","panel","rate","arm","lead","mse"]]


def rows():
    physical=[]
    for seed in SEEDS:
        source=WIDE if seed==SEED else FITTED/str(seed)
        for folder in (source,NATIVE_CLOCK_FIT/str(seed),WIDE_HISTORY/str(seed),OBSERVED/str(seed),HISTORY_CLOCK_FIT/str(seed)):
            physical.append(load(folder))
    blends=load(BLENDS)
    physical.append(blends[blends.arm.isin((BLEND,FROZEN))])
    raw=pd.concat(physical,ignore_index=True).query('checkpoint==480 and arm in @NAMES')
    coords=["domain","panel","arm","lead","file","rate","seed"]
    points=raw.groupby(coords).mse.mean().reset_index()
    assert points.groupby(coords[:-1]).seed.nunique().eq(len(SEEDS)).all()
    known=(points.groupby(coords[:-1]).mse.mean().reset_index())
    rates=known.groupby([c for c in coords[:-1] if c!="file"]).mse.mean().reset_index().assign(rate=lambda x:x.rate.astype(str))
    pooled=known.groupby(coords[:-2]).mse.mean().groupby(level=[0,1,2,3]).mean().reset_index().assign(rate="pooled")
    gathered=pd.concat((rates,pooled,native_curves()),ignore_index=True)
    assert not gathered.duplicated(["domain","panel","arm","lead","rate"]).any()
    return gathered


def common_plot():
    physical=[]
    for seed in SEEDS:
        for root in (NATIVE_CLOCK_FIT,HISTORY_CLOCK_FIT):
            f=root/str(seed)
            trusted(f,"common_physical_leads.csv.gz")
            physical.append(pd.read_csv(f/"common_physical_leads.csv.gz").query('checkpoint==480 and arm in @NAMES'))
    data=pd.concat(physical,ignore_index=True)
    keys=["arm","rate","file","common_lead","physical_tau"]
    stats=data.groupby([*keys,"seed"])[["mse","common_lag"]].mean().groupby(level=keys).mean().reset_index()
    stats.to_csv(OUT/"common_clock_files.csv.gz",index=False,compression="gzip")
    table=stats.groupby(["arm","rate","common_lead","physical_tau"])[["mse","common_lag"]].mean().reset_index()
    table.to_csv(OUT/"common_clock.csv",index=False)
    for rate,v in table.groupby("rate"):
        fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
        for arm in (BASE,HIST_BASE,ORDER[1],ORDER[2],HISTORY_CLOCK[2]):
            r=v[v.arm.eq(arm)].sort_values("common_lead")
            assert r.common_lead.to_list()==list(range(1,11))
            ax.plot(r.physical_tau,r.mse,marker="o",ms=3,label=NAMES[arm])
        ax.set(xlabel="Forecast lead (physical time)",ylabel="Physical velocity MSE")
        ax.legend(ncol=2,fontsize=8,frameon=False)
        ax.grid(axis="y",alpha=.2)
        fig.savefig(OUT/f"numerical_cylinder_common_rate{rate}_mse.png",dpi=150)
        plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    data=rows()
    data.to_csv(OUT/"full_leads.csv",index=False)
    for (domain,panel,rate),p in data.groupby(["domain","panel","rate"]):
        if rate!="pooled" and domain!="numerical_cylinder":
            continue
        if "native" not in p.arm.unique():
            continue
        table=p.pivot(index="lead",columns="arm",values="mse")
        assert table.index.to_list()==list(range(1,21))
        render(table,{k:v for k,v in NAMES.items() if k in table},OUT/f"{domain}_{panel}_{rate}")
    common_plot()
    for path in OUT.glob("*.png"):
        with Image.open(path) as f:
            assert f.size==(1500,600)
    save(OUT,code=digest(Path(__file__)),seeds=list(SEEDS),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    main()
