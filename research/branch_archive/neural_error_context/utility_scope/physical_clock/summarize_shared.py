"""File-level confidence intervals for the exact common physical times."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_alignment import paired

HERE=Path(__file__).resolve().parent


def score_tables():
    d=pd.read_csv(HERE/"matched_leads.csv.gz")
    d=d.rename(columns={"member_rate":"rate"})
    key=["role","domain","file","rate","seed","center","fit_scope","arm"]
    files=d.groupby(key).mse.mean().reset_index()
    files.to_csv(HERE/"matched_file_risk.csv.gz",index=False)
    results=[]
    common=(("issued","frozen"),("resident_rank2","frozen"),("transferred_rank2","frozen"),
            ("positive_ray","frozen"),("substituted_same_energy","frozen"),
            ("resident_rank2","transferred_rank2"),("positive_ray","issued"),
            ("issued","substituted_same_energy"))
    for (center,scope,seed),x in files.groupby(["center","fit_scope","seed"]):
        cohorts=[("all",x),*list(x.groupby("domain"))]
        for domain,g in cohorts:
            for rate in ("paired_avg",1,2):
                h=g if rate=="paired_avg" else g[g.rate.eq(rate)]
                for a,b in common:
                    if {a,b}<=set(h.arm):
                        data=paired(h,"mse","arm",a,b)
                        results.append(dict(center=center,scope=scope,seed=seed,rate=rate,
                                            cohort=domain,arm=a,reference=b,**data))
    pd.DataFrame(results).to_csv(HERE/"matched_intervals.csv",index=False)
    return d,files


def geometry_tables():
    g=pd.read_csv(HERE/"matched_geometry.csv")
    measures=["native_cos","derivative_cos","overlap","active_rank_fraction",
        "issued_energy_rate1","issued_energy_rate2","issued_alignment_rate1",
        "issued_alignment_rate2","positive_ray_gain_rate1","positive_ray_gain_rate2"]
    h=g.groupby(["center","fit_scope","seed","domain","file"])[measures].mean()
    h.to_csv(HERE/"shared_geometry_by_file.csv")
    out=[]
    rng=np.random.default_rng(4829)
    for (center,scope,seed,domain),v in h.groupby(level=[0,1,2,3]):
        a=v.to_numpy()
        indices=rng.integers(len(a),size=(4000,len(a)))
        sample=a[indices].mean(1)
        for j,metric in enumerate(measures):
            if not np.isnan(a[:,j]).all():
                q=np.quantile(sample[:,j],[.025,.975])
                out.append(dict(center=center,scope=scope,seed=seed,domain=domain,metric=metric,
                                value=a[:,j].mean(),lower=q[0],upper=q[1],files=len(v)))
    pd.DataFrame(out).to_csv(HERE/"geometry_intervals.csv",index=False)


def plot(d):
    h=d[d.center.eq("strong_state")&d.fit_scope.eq("cylinder_high")&d.arm.isin(
         ("issued","frozen","positive_ray","resident_rank2","transferred_rank2","substituted_same_energy"))]
    h=h.groupby(["rate","seed","file","arm","physical_lead_time"]).mse.mean().groupby(
        level=[0,1,3,4]).mean().groupby(level=[0,2,3]).mean().reset_index()
    colors={"issued":"#1b5c85","frozen":"#5c5c5c","positive_ray":"#8255a6","resident_rank2":"#158770",
            "transferred_rank2":"#db8650","substituted_same_energy":"#a23b49"}
    names=dict(issued="Issued correction",frozen="Frozen centre",positive_ray="Offline magnitude fit",
               resident_rank2="Offline resident axes",transferred_rank2="Offline transferred axes",
               substituted_same_energy="Swapped with matched energy")
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for step,ax in enumerate(axes,1):
        p=h[h.rate.eq(step)]
        for arm,x in p.groupby("arm"):
            ax.plot(x.physical_lead_time,x.mse*1e6,marker=".",lw=1.45,c=colors[arm],label=names[arm])
        ax.set_title(f"Cadence {step}")
        ax.set_xlabel("Physical lead (s)")
        ax.grid(alpha=.20)
    axes[0].set_ylabel("Physical MSE × $10^6$")
    axes[1].legend(frameon=False,fontsize=7.5)
    fig.tight_layout()
    fig.savefig(HERE/"shared_high_cylinder.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    forecast,_=score_tables()
    geometry_tables()
    plot(forecast)
