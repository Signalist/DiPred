"""Compare locked full-field predictions with the same-window spatial forecast."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd

from fit_phase import save, trusted
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from spatial_model import ARMS
from train_full_field import OUT, PRIMARY, STEPS


METRICS=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4",
         "coarse","detail","fluctuation","fluct_corr")
STYLE={
    "native":("Native DiPred","#777777"),
    "simple_refit":("SimpleRes","#9467bd"),
    "frozen_spatial":("Frozen spatial correction","#292929"),
    PRIMARY:("Signed recurrence","#0079aa"),
    "signed_nonrecurrent":("Signed nonrecurrent","#cf7d00"),
    "empty_recurrent":("No signed context","#228364"),
    "history_nonrecurrent":("History only","#b0456d"),
}


def base(scope):
    return "midpoint_spatial" if scope=="numeric_midpoint" else "frozen_spatial"


def all_predictions():
    bank={}
    for p in sorted((OUT/"scores").glob("*/*/leads.csv.gz")):
        r=trusted(p.parent,p.name)
        assert r["new_native_denoises"]==r["new_confirmation_opened"]==0
        bank.setdefault(r["scope"],[]).append(pd.read_csv(p))
    assert set(bank)=={"source_held","registered_replay","numeric_strong","numeric_midpoint"}
    return {k:pd.concat(v,ignore_index=True) for k,v in bank.items()}


def scoring(p,scope):
    q=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),
               late5=p.mse.where(p.lead.ge(16)))
    anchor=base(scope)
    comparisons={(a,anchor) for a in ARMS}
    comparisons|={(PRIMARY,r) for r in q.arm.unique() if r!=PRIMARY}
    comparisons|={("history_nonrecurrent","frozen_history_spatial"),
                  ("signed_nonrecurrent","empty_recurrent")}
    rows=[]
    for step,g in q.groupby("checkpoint"):
        plan=[("full",g),*((f"rate{k}",v) for k,v in g.groupby("rate"))]
        plan.extend((f"matched{k}",v) for k,v in shared_clock(g).groupby("rate"))
        for pace,part in plan:
            metrics=("mse","coarse","detail") if pace.startswith("matched") else METRICS
            for seed,w in ((0,part),*part.groupby("seed")):
                orig=files(w,["arm"],metrics)
                for metric in metrics:
                    v=orig[metric].unstack("arm")
                    for a,b in sorted(comparisons):
                        if a not in v or b not in v:
                            continue
                        r=boot(v[[a,b]],gain)
                        if r:
                            rows.append(dict(scope=scope,checkpoint=int(step),clock=pace,metric=metric,
                                             seed=int(seed),arm=a,reference=b,**r))
    return pd.DataFrame(rows)


def make_curves(p,scope):
    k=["checkpoint","rate","lead","arm"]
    r=files(p,k,("mse",)).groupby(level=k).mean().reset_index()
    for key,name in (("native","native_mse"),(base(scope),"anchor_mse")):
        a=r[r.arm.eq(key)].rename(columns={"mse":name})
        r=r.merge(a[k[:-1]+[name]],on=k[:-1],validate="many_to_one")
    return r.assign(scope=scope,vs_native=100*(1-r.mse/r.native_mse),vs_spatial=100*(1-r.mse/r.anchor_mse))


def plot(c,root):
    for (scope,rate),g in c[c.checkpoint.eq(STEPS[-1])].groupby(["scope","rate"]):
        for metric,ylabel in (("mse","Physical velocity MSE"),("vs_native","MSE reduction vs Native (%)"),
                              ("vs_spatial","MSE reduction vs frozen spatial (%)")):
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            for arm,(label,color) in STYLE.items():
                key=base(scope) if arm=="frozen_spatial" else arm
                if metric=="vs_spatial" and arm in ("native","simple_refit"):
                    continue
                part=g[g.arm.eq(key)].sort_values("lead")
                if part.empty:
                    continue
                assert part.lead.tolist()==list(range(1,21))
                ax.plot(part.lead,part[metric],label=label,color=color,
                        ls="--" if arm=="frozen_spatial" else "-",lw=1.45,marker="o",ms=2)
            if metric=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,color="#777777",lw=.65)
            ax.set(xlabel="Forecast frame",ylabel=ylabel,xticks=[1,5,10,15,20],xlim=(.8,20.2))
            ax.legend(frameon=False,ncol=2,fontsize=7.6)
            ax.grid(axis="y",alpha=.17)
            path=root/f"{scope}_rate{rate}_{metric}.png"
            fig.savefig(path,dpi=150)
            plt.close(fig)
            with Image.open(path) as im:
                assert im.size==(1500,600)


def run():
    curves=[]
    for scope,p in all_predictions().items():
        group=["group","file","origin","rate","boundary","checkpoint","arm","seed"]
        assert not p.duplicated(group+["lead"]).any()
        assert p.groupby(group).lead.nunique().eq(20).all()
        where=OUT/"comparison"/scope
        where.mkdir(exist_ok=True,parents=True)
        r=scoring(p,scope)
        r.to_csv(where/"paired.csv",index=False)
        fields=("mse","base","energy","alignment","utility","coarse","detail")
        q=files(p,["checkpoint","arm"],fields).groupby(level=["checkpoint","arm"]).mean()
        q.to_csv(where/"physics.csv")
        save(where,source=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)
        curves.append(make_curves(p,scope))
        s=r.query('clock=="full" and metric=="mse" and seed==0')
        z=s[s.reference.eq(base(scope))|s.reference.eq("signed_nonrecurrent")]
        print(scope,z[["checkpoint","arm","reference","effect_pct","reynolds_lo","reynolds_hi"]]
              .round(6).to_string(index=False),flush=True)
    folder=OUT/"figures"
    folder.mkdir(exist_ok=True)
    v=pd.concat(curves,ignore_index=True)
    v.to_csv(folder/"curves.csv",index=False)
    plot(v,folder)
    save(folder,code=filestamp(__file__),dimensions=[1500,600],lead_count=20,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
