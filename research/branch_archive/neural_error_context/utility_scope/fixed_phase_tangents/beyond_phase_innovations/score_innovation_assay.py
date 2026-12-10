"""Compare issued non-phase predictions at complete and exactly shared clocks."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd

from calibration_data import SERIES
from fit_phase import save, trusted
from run_phase import SEEDS
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from innovation_assay import HERE, OUT, READERS

METRICS=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr")
MAIN_LABELS={"native_support":"Native + signed support","native_clock":"Native + lead",
             "native_scrambled":"Native + shifted support","history_support":"History + signed support",
             "shifted_native_support":"Shifted Native + support"}


def panels():
    for scope in SERIES:
        arms,oracles=[],[]
        for seed in SEEDS:
            for fold in ((3,) if scope==SERIES[-1] else (0,1,2)):
                d=OUT/str(seed)/str(fold)
                r=trusted(d,"leads.csv.gz")
                assert not set(r["source_groups"])&set(r["held_groups"])
                trusted(d,"oracle.csv.gz")
                arms.append(pd.read_csv(d/"leads.csv.gz"))
                oracles.append(pd.read_csv(d/"oracle.csv.gz"))
        yield scope,pd.concat(arms,ignore_index=True),pd.concat(oracles,ignore_index=True)
    for scope in ("poitiers","numeric"):
        root=OUT/scope
        r=trusted(root/"score","leads.csv.gz")
        trusted(root/"score","oracle.csv.gz")
        assert r["issue"]==filestamp(root/"receipt.json")
        yield scope,pd.read_csv(root/"score"/"leads.csv.gz"),pd.read_csv(root/"score"/"oracle.csv.gz")


def files(p,k,metrics):
    index=["group","file",*k]
    return p.groupby([*index,"seed"])[list(metrics)].mean().groupby(level=index).mean()


def shared_clock(p):
    fast=p.rate.eq(1)&p.lead.mod(2).eq(0)
    slow=p.rate.eq(2)&p.lead.le(10)
    u=p[fast|slow].copy()
    u["physical_index"]=np.where(u.rate.eq(1),u.lead//2,u.lead)
    return u


def pair_point(p,scope):
    q=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    plans=[("full",q,METRICS)]
    plans.extend((f"rate{r}",v,METRICS) for r,v in q.groupby("rate"))
    if scope!="poitiers":
        by_clock=shared_clock(q)
        plans.extend((f"matched{r}",v,("mse",)) for r,v in by_clock.groupby("rate"))
    all_pairs={(a,"frozen") for a in READERS}
    all_pairs|={("native_support",v) for v in READERS if v!="native_support"}
    all_pairs|={("history_support","history_clock")}
    results=[]
    for label,data,metrics in plans:
        for seed, v in ((0,data),*((s,data[data.seed.eq(s)]) for s in SEEDS)):
            u=files(v,["arm"],metrics)
            for k in metrics:
                a=u[k].unstack()
                for left,right in sorted(all_pairs):
                    if left not in a or right not in a:
                        continue
                    stat=boot(a[[left,right]],gain)
                    if stat:
                        results.append(dict(scope=scope,clock=label,seed=seed,metric=k,arm=left,reference=right,**stat))
    return pd.DataFrame(results)


def pair_oracle(p,scope):
    plans=[("full",p)]
    plans.extend((f"rate{r}",v) for r,v in p.groupby("rate"))
    if scope!="poitiers":
        plans.extend((f"matched{r}",v) for r,v in shared_clock(p).groupby("rate"))
    rows=[]
    for key,data in plans:
        v=files(data,["arm"],("reference","oracle_mse","rank","cap"))
        for arm,r in v.groupby(level="arm"):
            rows.append(dict(scope=scope,clock=key,arm=arm,reference="frozen",
                             active_rank_two=r["rank"].mean(),average_budget_rms=r.cap.mean(),
                             **boot(r[["oracle_mse","reference"]],gain)))
        w=v.oracle_mse.unstack("arm")
        for peer in ("history_innovation","shifted_innovation"):
            rows.append(dict(scope=scope,clock=key,arm="native_innovation",reference=peer,
                             active_rank_two=v["rank"].mean(),average_budget_rms=v.cap.mean(),
                             **boot(w[["native_innovation",peer]],gain)))
    return pd.DataFrame(rows)


def curves(p,scope):
    k=("arm","rate","lead")
    a=files(p,k,("mse","base","energy","alignment")).groupby(level=list(k)).mean().reset_index()
    return a.assign(scope=scope,gain_pct=100*(1-a.mse/a.base))


def figures(d,where):
    paths=[]
    for scope,u in d.groupby("scope"):
        for rate,p in u.groupby("rate"):
            fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
            b=p[p.arm.eq("frozen")].sort_values("lead")
            assert b.lead.tolist()==list(range(1,21))
            ax[0].plot(b.lead,b.mse,label="Frozen strong point",color="#666666",lw=1.3)
            for arm,name in MAIN_LABELS.items():
                v=p[p.arm.eq(arm)].sort_values("lead")
                assert v.lead.tolist()==list(range(1,21))
                ax[0].plot(v.lead,v.mse,label=name,lw=1.25,marker=".",ms=3)
                ax[1].plot(v.lead,v.gain_pct,lw=1.25,marker=".",ms=3)
            ax[0].set(title="Full physical risk",ylabel="Velocity MSE")
            ax[1].set(title="Additional correction",ylabel="MSE reduction (%)")
            ax[1].axhline(0,color="#777777",lw=.6)
            for a in ax:
                a.set(xlabel="Forecast lead",xticks=[1,5,10,15,20],xlim=(.8,20.2))
                a.grid(axis="y",alpha=.2)
            ax[0].legend(fontsize=6.5,ncol=2,framealpha=.9,edgecolor="none")
            dest=where/f"{scope}_rate{rate}.png"
            fig.savefig(dest,dpi=150)
            plt.close(fig)
            assert Image.open(dest).size==(1500,600)
            paths.append(dest)
    assert len(paths)==7


def run():
    leads=[]
    for scope,p,o in panels():
        assert p.groupby(["file","rate","origin","seed","arm"]).lead.nunique().eq(20).all()
        r=OUT/"comparison"/scope
        r.mkdir(exist_ok=True,parents=True)
        a=pair_point(p,scope)
        b=pair_oracle(o,scope)
        a.to_csv(r/"paired.csv",index=False)
        b.to_csv(r/"oracle.csv",index=False)
        f=files(p,["arm"],("mse","base","energy","alignment","utility")).groupby("arm").mean()
        f.to_csv(r/"physical_components.csv")
        leads.append(curves(p,scope))
        save(r,name=scope,code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)
        print(scope,flush=True)
        print(a.query('clock=="full" and seed==0 and metric=="mse"')[["arm","reference","effect_pct","reynolds_lo","reynolds_hi"]].round(5).to_string(index=False),flush=True)
        print(b.query('clock=="full"')[["arm","reference","effect_pct","reynolds_lo","reynolds_hi"]].round(5).to_string(index=False),flush=True)
    p=OUT/"figures"
    p.mkdir(exist_ok=True)
    d=pd.concat(leads,ignore_index=True)
    d.to_csv(p/"curves.csv",index=False)
    figures(d,p)
    save(p,code=filestamp(__file__),lead_count=20,dimensions=[1500,600],new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
