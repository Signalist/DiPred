"""Score coverage and width interactions at the common issued numerical point."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd

from fit_phase import save, trusted
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from train_coverage import FIELD_FIT, METHODS, OUT, SEED


ANCHOR="frozen_spatial"
EARLIER="disjoint_old_source"
FIELDS=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr")


def read():
    built=[]
    for p in sorted(f for f in OUT.glob("*/leads.csv.gz") if f.parent.name.isdigit()):
        trusted(p.parent,p.name)
        built.append(pd.read_csv(p))
    assert len(built)==7
    q=pd.concat(built,ignore_index=True)
    old=FIELD_FIT/"scores"/str(SEED)/"numeric_strong"
    trusted(old,"leads.csv.gz")
    prev=pd.read_csv(old/"leads.csv.gz")
    keep=["empty_recurrent","native","simple_refit","strong_direct","empirical","fforma6","frozen_history_spatial"]
    prev=prev[prev.arm.isin(keep)].assign(arm=lambda t:t.arm.replace({"empty_recurrent":EARLIER}))
    k=["group","file","origin","rate","boundary","seed","checkpoint","lead"]
    joined=q[q.arm.eq(ANCHOR)][k].merge(prev,on=k,validate="one_to_many")
    assert len(joined)==len(prev) and joined.arm.nunique()==len(keep)
    r=pd.concat((q,joined),ignore_index=True)
    assert not r.duplicated(k+["arm"]).any()
    assert r.groupby(k[:-1]+["arm"]).lead.nunique().eq(20).all()
    return r


def label_segments(data):
    x=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),
                  late5=data.mse.where(data.lead.ge(16)))
    for checkpoint,q in x.groupby("checkpoint"):
        yield checkpoint,"full",q
        for rate,p in q.groupby("rate"):
            yield checkpoint,f"rate{rate}",p
        for rate,p in shared_clock(q).groupby("rate"):
            yield checkpoint,f"matched{rate}",p


def effect(p):
    matched=[
        ("mixed_w16","current_w16"),("mixed_w8","current_w8"),("mixed_w8","mixed_w16"),
        ("current_w8","current_w16"),("mixed_w16","old_w16"),("mixed_w16",EARLIER),
        ("mixed_w8",EARLIER),(EARLIER,ANCHOR),
        *(("mixed_w16",b) for b in ("native","simple_refit","strong_direct","empirical","fforma6","frozen_history_spatial")),
        *((a,ANCHOR) for a in METHODS),
    ]
    rows,inter=[],[]
    for s,clock,q in label_segments(p):
        measures=("mse",) if clock.startswith("matched") else FIELDS
        f=files(q,["arm"],measures)
        for name in measures:
            u=f[name].unstack("arm")
            for a,b in matched:
                value=boot(u[[a,b]],gain)
                rows.append(dict(checkpoint=s,clock=clock,arm=a,reference=b,metric=name,**value))
            if name in ("mse","first","early5","late5","dynamic"):
                cols=["current_w16","mixed_w16","current_w8","mixed_w8",ANCHOR]
                def interaction(x):
                    return 100*((x[...,2]-x[...,3])-(x[...,0]-x[...,1]))/x[...,4]
                a=boot(u[cols],interaction)
                inter.append(dict(checkpoint=s,clock=clock,metric=name,
                                  contrast="coverage_gain_w8_minus_w16_in_baseline_percentage_points",
                                  **{k:v for k,v in a.items() if k not in ("candidate_mse","reference_mse")}))
    return pd.DataFrame(rows),pd.DataFrame(inter)


def draw(p,where):
    key=["checkpoint","rate","lead","arm"]
    q=files(p,key,("mse",)).groupby(level=key).mean().reset_index()
    prior=q[q.arm.eq("native")][key[:-1]+["mse"]].rename(columns={"mse":"native_mse"})
    strong=q[q.arm.eq(ANCHOR)][key[:-1]+["mse"]].rename(columns={"mse":"strong_mse"})
    q=q.merge(prior,on=key[:-1],validate="many_to_one").merge(strong,on=key[:-1],validate="many_to_one")
    q=q.assign(vs_native=100*(1-q.mse/q.native_mse),vs_spatial=100*(1-q.mse/q.strong_mse))
    q.to_csv(where/"curves.csv",index=False)
    series={
        "native":("Native DiPred","#777777"),"simple_refit":("SimpleRes","#9860a1"),
        ANCHOR:("Frozen strong spatial","#222222"),
        "current_w16":("Current only, width 16","#d07a00"),"current_w8":("Current only, width 8","#bb436c"),
        "mixed_w16":("Mixed, width 16","#007baa"),"mixed_w8":("Mixed, width 8","#2d936a"),
        "old_w16":("Old only, width 16","#66593e"),
    }
    for rate,z in q[q.checkpoint.eq(384)].groupby("rate"):
        for name,ylabel in (("mse","Physical velocity MSE"),("vs_native","MSE reduction vs Native (%)"),
                            ("vs_spatial","MSE reduction vs strong spatial (%)")):
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            for key,(label,color) in series.items():
                if name=="vs_spatial" and key in ("native","simple_refit"):
                    continue
                r=z[z.arm.eq(key)].sort_values("lead")
                assert r.lead.tolist()==list(range(1,21))
                ax.plot(r.lead,r[name],label=label,color=color,
                        ls="--" if key==ANCHOR else "-",lw=1.4,marker="o",ms=2)
            if name=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,color="#777777",lw=.5)
            ax.set(xlabel="Forecast frame",ylabel=ylabel,xticks=[1,5,10,15,20],xlim=(.8,20.2))
            ax.grid(axis="y",alpha=.18)
            ax.legend(ncol=3,fontsize=7,frameon=False)
            out=where/f"rate{rate}_{name}.png"
            fig.savefig(out,dpi=150)
            plt.close(fig)
            with Image.open(out) as image:
                assert image.size==(1500,600)


def run():
    p=read()
    where=OUT/"comparison"
    fig=OUT/"figures"
    where.mkdir(exist_ok=True)
    fig.mkdir(exist_ok=True)
    a,b=effect(p)
    a.to_csv(where/"paired.csv",index=False)
    b.to_csv(where/"interaction.csv",index=False)
    q=p[p.arm.isin((*METHODS,ANCHOR))]
    stats=files(q,["checkpoint","arm"],("mse","base","energy","alignment","utility"))
    stats.groupby(level=["checkpoint","arm"]).mean().to_csv(where/"physics.csv")
    save(where,source=filestamp(__file__),training_receipt=filestamp(OUT/"receipt.json"),
         new_native_denoises=0,new_confirmation_opened=0)
    draw(p,fig)
    save(fig,source=filestamp(__file__),lead_count=20,dimensions=[1500,600],figures=6,
         new_native_denoises=0,new_confirmation_opened=0)
    print(a.query('clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)
    print(a.query('checkpoint==384 and clock=="rate1" and metric=="first"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
