"""Produce source-held and archived-transfer statistics from sealed 20-lead predictions."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd

from fit_phase import save, trusted
from score_after_history import POINT_KEYS, panels as prior_panels
from score_innovation_assay import METRICS, files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from rank_model import ARMS
from run_rank_state import OUT, STEPS


PRIMARY="signed_recurrent1"
PRIMARY_FOUR="signed_recurrent4"
LABELS={
    "frozen":("Strong point + history update","#292929"),
    "native":("Native DiPred","#777777"),
    "simple_refit":("SimpleRes","#8157a3"),
    PRIMARY:("Signed recurrence k=1","#0072a1"),
    PRIMARY_FOUR:("Signed recurrence k=4","#218460"),
    "signed_nonrecurrent":("Signed nonrecurrent","#d77e00"),
}
PRIOR_ARMS={"native","simple_refit","ordinary_ridge","strong_direct","motion_specialist","empirical","fforma6",
            "native_after_h_clock","native_after_history"}


def current():
    made={}
    for x in sorted((OUT/"fits").glob("*/*/leads.csv.gz")):
        rec=trusted(x.parent,x.name)
        made.setdefault(rec["scope"],[]).append(pd.read_csv(x))
    for scope in ("poitiers","numeric"):
        loc=OUT/"transfer"/scope
        x=trusted(loc/"score","leads.csv.gz")
        assert x["issued"]==filestamp(loc/"receipt.json")
        made[scope]=[pd.read_csv(loc/"score"/"leads.csv.gz")]
    for scope,p,_ in prior_panels():
        model=pd.concat(made[scope],ignore_index=True)
        anchors=model[model.arm.eq("frozen")][POINT_KEYS+["checkpoint"]]
        known=p[p.arm.isin(PRIOR_ARMS)]
        known=known.merge(anchors,on=POINT_KEYS,validate="many_to_many")
        assert known.groupby(["arm","checkpoint"]).size().eq(len(anchors)//len(STEPS)).all()
        yield scope,pd.concat([model,known],ignore_index=True)


def measure(scope,points):
    ext=points.assign(first=points.mse.where(points.lead.eq(1)),early5=points.mse.where(points.lead.le(5)),
                      late5=points.mse.where(points.lead.ge(16)))
    comparisons={(arm,"frozen") for arm in ARMS}
    other=set(points.arm.unique())-{"frozen",PRIMARY,PRIMARY_FOUR}
    comparisons.update((primary,b) for primary in (PRIMARY,PRIMARY_FOUR) for b in other)
    comparisons.add((PRIMARY_FOUR,PRIMARY))
    rows=[]
    for step,p in ext.groupby("checkpoint"):
        plans=[("full",p),*((f"rate{k}",v) for k,v in p.groupby("rate"))]
        if scope!="poitiers":
            plans.extend((f"matched{k}",v) for k,v in shared_clock(p).groupby("rate"))
        for label,v in plans:
            metrics=("mse",) if label.startswith("matched") else METRICS
            for seed,sel in ((0,v),*v.groupby("seed")):
                f=files(sel,["arm"],metrics)
                for metric in metrics:
                    wide=f[metric].unstack("arm")
                    for a,b in sorted(comparisons):
                        value=boot(wide[[a,b]],gain)
                        if value:
                            rows.append(dict(scope=scope,checkpoint=int(step),clock=label,seed=int(seed),
                                           metric=metric,arm=a,reference=b,
                                           absolute_difference=value["candidate_mse"]-value["reference_mse"],**value))
    return pd.DataFrame(rows)


def curves(points,scope):
    k=["checkpoint","rate","lead","arm"]
    a=files(points,k,("mse",)).groupby(level=k).mean().reset_index()
    for key,name in (("native","native_mse"),("frozen","anchor_mse")):
        anchor=a[a.arm.eq(key)].rename(columns={"mse":name})
        a=a.merge(anchor[k[:3]+[name]],on=k[:3],validate="many_to_one")
    return a.assign(scope=scope,vs_native=100*(1-a.mse/a.native_mse),vs_anchor=100*(1-a.mse/a.anchor_mse))


def plot(d,path):
    main=d[d.checkpoint.eq(STEPS[-1])]
    for (scope,rate),p in main.groupby(["scope","rate"]):
        for y,title in (("mse","Physical velocity MSE"),("vs_native","MSE reduction vs Native (%)"),
                        ("vs_anchor","MSE reduction vs strong point (%)")):
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            for arm,(label,color) in LABELS.items():
                if y=="vs_anchor" and arm in ("native","simple_refit"):
                    continue
                z=p[p.arm.eq(arm)].sort_values("lead")
                assert z.lead.tolist()==list(range(1,21))
                ax.plot(z.lead,z[y],label=label,color=color,ls="--" if arm=="frozen" else "-",
                        lw=1.5,marker="o",ms=2)
            if y=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,color="#777777",lw=.5)
            ax.set(xlabel="Forecast frame",ylabel=title,xticks=[1,5,10,15,20],xlim=(.8,20.2))
            ax.grid(axis="y",alpha=.2)
            ax.legend(ncol=2,fontsize=8,frameon=False)
            out=path/f"{scope}_rate{rate}_{y}.png"
            fig.savefig(out,dpi=150)
            plt.close(fig)
            with Image.open(out) as tile:
                assert tile.size==(1500,600)


def run():
    dest=OUT/"comparison"
    dest.mkdir(exist_ok=True)
    ratios=[]
    for scope, points in current():
        assert not points.duplicated(POINT_KEYS+["arm","checkpoint"]).any()
        assert points.groupby(POINT_KEYS[:-1]+["arm","checkpoint"]).lead.nunique().eq(20).all()
        folder=dest/scope
        folder.mkdir(exist_ok=True)
        paired=measure(scope,points)
        paired.to_csv(folder/"paired.csv",index=False)
        measures=("mse","energy","alignment","utility","base")
        q=points[points.arm.isin([*ARMS,"frozen"])]
        parts=files(q,["checkpoint","arm"],measures)
        parts.groupby(level=["checkpoint","arm"]).mean().to_csv(folder/"components.csv")
        save(folder,source=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)
        ratios.append(curves(points,scope))
        r=paired.query('clock=="full" and seed==0 and metric=="mse"')
        r=r[r.reference.eq("frozen")|r.reference.eq("signed_nonrecurrent")]
        print(scope,r[["checkpoint","arm","reference","effect_pct","reynolds_lo","reynolds_hi"]]
              .round(5).to_string(index=False),flush=True)
    folder=OUT/"figures"
    folder.mkdir(exist_ok=True)
    all_=pd.concat(ratios,ignore_index=True)
    all_.to_csv(folder/"curves.csv",index=False)
    plot(all_,folder)
    save(folder,source=filestamp(__file__),dimensions=[1500,600],lead_count=20,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
