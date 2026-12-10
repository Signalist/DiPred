"""File-paired attribution, complete lead curves and physical comparisons."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd

from calibration_data import SERIES
from fit_phase import save, trusted
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from ladder import CENTERS, HERE, OUT, SEEDS

BANDS = {"full": lambda x:x.lead>0, "first":lambda x:x.lead==1,
         "first4":lambda x:x.lead<=4, "late5":lambda x:x.lead>=16}
RI = ("base_mse","mse","utility","dot","energy","ray_positive","ray_signed")
LABELS={"native":"Native","simple":"SimpleRes","direct":"Strong direct","history":"Strict history",
        "blend":"Equal field blend","calibrated":"Calibrated blend"}


def grouped(frame,condition,fields):
    k=["group","file",*condition]
    return frame.groupby([*k,"seed"])[list(fields)].mean().groupby(level=k).mean()


def tables():
    for scope in SERIES:
        risk, decomp=[],[]
        for seed in SEEDS:
            for fold in ((3,) if scope==SERIES[-1] else (0,1,2)):
                loc=OUT/str(seed)/str(fold)
                trusted(loc,"lead_risk.csv.gz")
                trusted(loc,"lead_decomposition.csv.gz")
                risk.append(pd.read_csv(loc/"lead_risk.csv.gz"))
                decomp.append(pd.read_csv(loc/"lead_decomposition.csv.gz"))
        yield scope,pd.concat(risk,ignore_index=True),pd.concat(decomp,ignore_index=True)
    root=OUT/"poitiers"
    rec=trusted(root/"score","lead_risk.csv.gz")
    trusted(root/"score","lead_decomposition.csv.gz")
    assert rec["issued"]==filestamp(root/"receipt.json")
    old=pd.read_csv(root/"score"/"lead_risk.csv.gz")
    yield "poitiers",old,pd.read_csv(root/"score"/"lead_decomposition.csv.gz")


def effect(x):
    return 100*x[...,0]/x[...,1]


def summarize(risk,trace,scope):
    rows,decomp,align=[],[],[]
    for band,take in BANDS.items():
        r=grouped(risk[take(risk)],["center","variant"],RI)
        tr=grouped(trace[take(trace)],["from_center","to_center"],
                   ("center_effect","action_effect","total_delta","base_mse_a","base_mse_b"))
        for (a,b),t in tr.groupby(level=["from_center","to_center"]):
            for field in ("center_effect","action_effect","total_delta"):
                delta=boot(t[[field,"base_mse_b"]],effect)
                delta["mean_utility_delta"]=delta.pop("candidate_mse")
                decomp.append(dict(scope=scope,band=band,from_center=a,to_center=b,term=field,**delta))
        for stage,k in r.groupby(level="center"):
            for variant,v in k.groupby(level="variant"):
                point=boot(v[["mse","base_mse"]],gain)
                dot=v["dot"]
                align.append(dict(scope=scope,band=band,center=stage,variant=variant,
                                  dot=dot.mean(),energy=v["energy"].mean(),utility=v["utility"].mean(),
                                  reference=v.base_mse.mean(),signed_cosine=dot.mean()/
                                  np.sqrt(max(v["energy"].mean()*v.base_mse.mean(),1e-30))))
                rows.append(dict(scope=scope,band=band,center=stage,variant=variant,reference="frozen",**point))
                if variant=="signed":
                    for field in ("ray_positive","ray_signed"):
                        rows.append(dict(scope=scope,band=band,center=stage,variant=field,reference="frozen",
                                         **boot(v[[field,"base_mse"]],gain)))
            point=k.mse.unstack("variant")
            for q in ("shifted","mask_matched_shifted","signed_outside_updates"):
                if q in point:
                    rows.append(dict(scope=scope,band=band,center=stage,variant="signed",reference=q,
                                     **boot(point[["signed",q]],gain)))
    return pd.DataFrame(rows),pd.DataFrame(decomp),pd.DataFrame(align)


def curve(risk,s):
    k=grouped(risk,["center","variant","lead"],RI).groupby(["center","variant","lead"]).mean().reset_index()
    k["mse_reduction_pct"]=100*(1-k.mse/k.base_mse)
    return k.assign(scope=s)


def figures(curves,stack,dest):
    for scope,x in curves.groupby("scope"):
        f,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        for center in CENTERS:
            q=x[(x.center==center)&(x.variant=="signed")].sort_values("lead")
            assert q.lead.tolist()==list(range(1,21))
            ax[0].plot(q.lead,q.base_mse,label=LABELS[center],lw=1.4,marker=".",ms=3.4)
            ax[1].plot(q.lead,q.mse_reduction_pct,lw=1.4,marker=".",ms=3.4)
        ax[0].set(ylabel="Physical velocity MSE",title="Frozen forecast")
        ax[1].set(ylabel="MSE reduction (%)",title="Matched signed correction")
        ax[1].axhline(0,color="#777777",lw=.6)
        ax[0].legend(fontsize=7,loc="best",ncol=2,frameon=False)
        for a in ax:
            a.set(xlabel="Forecast lead",xticks=[1,5,10,15,20],xlim=(.8,20.2))
            a.grid(axis="y",alpha=.2)
        path=dest/f"full_leads_{scope}.png"
        f.savefig(path,dpi=150)
        plt.close(f)
        assert Image.open(path).size==(1500,600)
    t=stack[(stack.band=="full")&(stack.from_center=="native")&(stack.to_center=="blend")]
    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    idx=np.arange(len(t.scope.unique()))
    n=t.pivot(index="scope",columns="term",values="effect_pct")
    ax.bar(idx-.22,n.center_effect,width=.21,label="Center change")
    ax.bar(idx,n.action_effect,width=.21,label="Direction change")
    ax.bar(idx+.22,n.total_delta,width=.21,label="Total change")
    pretty={"measured_original":"Original measured","measured_expanded":"Expanded measured","poitiers":"Old Poitiers"}
    ax.set_xticks(idx)
    ax.set_xticklabels([pretty[k] for k in n.index])
    ax.set(ylabel="Utility change / blend MSE (%)",title="Native to equal field blend")
    ax.axhline(0,color="#666666",lw=.7)
    ax.grid(axis="y",alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(dest/"native_to_blend_decomposition.png",dpi=150)
    plt.close(fig)
    assert Image.open(dest/"native_to_blend_decomposition.png").size==(1500,600)


def main():
    leads,paths=[],[]
    for scope,risk,trace in tables():
        dest=OUT/"comparison"/scope
        dest.mkdir(exist_ok=True,parents=True)
        assert set(risk.center)==set(CENTERS) and set(risk.lead)==set(range(1,21))
        assert risk.groupby(["file","origin","rate","seed","center","variant"]).lead.nunique().eq(20).all()
        result,decomp,alignment=summarize(risk,trace,scope)
        result.to_csv(dest/"paired.csv",index=False)
        decomp.to_csv(dest/"decomposition.csv",index=False)
        alignment.to_csv(dest/"alignment.csv",index=False)
        leads.append(curve(risk,scope))
        paths.append(decomp)
        save(dest,scope=scope,code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)
        print(scope,flush=True)
        print(result.query('band=="full" and ((variant=="signed") or (variant=="ray_signed"))')[
            ["center","variant","reference","effect_pct","reynolds_lo","reynolds_hi"]].round(5).to_string(index=False),flush=True)
        print(decomp.query('band=="full" and from_center=="native" and to_center=="blend"')[
            ["term","effect_pct","reynolds_lo","reynolds_hi"]].round(6).to_string(index=False),flush=True)
    fig=OUT/"figures"
    fig.mkdir(exist_ok=True)
    x=pd.concat(leads,ignore_index=True)
    x.to_csv(fig/"curves.csv",index=False)
    figures(x,pd.concat(paths,ignore_index=True),fig)
    save(fig,leads=20,dimensions=[1500,600],new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    main()
