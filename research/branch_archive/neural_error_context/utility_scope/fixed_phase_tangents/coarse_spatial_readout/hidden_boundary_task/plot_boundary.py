"""Plot verified full-lead measured and numerical physical scores."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd

from fit_phase import save
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
OUT=HERE/"figures"
MEASURED={
    "native":("Native","#69727d",":"),
    "simple_refit":("SimpleRes","#a58155",":"),
    "published_hidden":("Frozen strong hidden","#174d82","-"),
    "same_coarse":("Matched coarse","#856896","--"),
    "detail_permuted":("Permuted detail","#bf8b50","--"),
    "detail_signed":("Aligned detail","#b74844","-"),
    "detail_no_signed":("Detail without signed errors","#137875","--"),
}
NUMERICAL={
    "native":("Native","#69727d",":"),
    "simple_refit":("SimpleRes","#a58155",":"),
    "reference":("Frozen strong direct","#174d82","-"),
    "numerical_detail":("Numerical source detail","#856896","--"),
    "mixed_coarse":("Mixed source coarse","#bf8b50","--"),
    "mixed_detail":("Mixed source detail","#137875","-"),
    "measured_only_transfer":("Measured-only transfer","#b74844","--"),
}


def curves(data,names):
    data=data.query('checkpoint==384 and arm in @names')
    p=data.groupby(["arm","lead","file","seed"],as_index=False).mse.mean()
    q=p.groupby(["arm","lead","file"],as_index=False).mse.mean()
    value=q.groupby(["arm","lead"],as_index=False).mse.mean()
    native=value.query('arm=="native"')[["lead","mse"]].rename(columns={"mse":"native"})
    score=value.merge(native,on="lead",validate="many_to_one")
    assert score.groupby("arm").lead.apply(lambda a:list(a)==list(range(1,21))).all()
    return score.assign(gain=100*(1-score.mse/score.native))


def panels(v,scope,legend):
    axis_title=("Original measured held groups" if scope=="measured_original" else scope.replace("_"," ").capitalize())
    for stat,label in (("mse","Physical velocity MSE"),("gain","MSE reduction vs Native (%)")):
        fig,ax=plt.subplots(figsize=(10,4),dpi=150)
        for k,(name,col,ls) in legend.items():
            q=v[v.arm.eq(k)]
            if len(q):
                ax.plot(q.lead,q[stat],label=name,color=col,linestyle=ls,lw=1.8,marker="o",ms=2.3)
        ax.set_title(axis_title,loc="left",weight="semibold")
        ax.set(xlabel="Forecast lead (frames)",ylabel=label,xticks=np.arange(1,21),xlim=(.65,20.35))
        if stat=="mse":
            ax.set_yscale("log")
        else:
            ax.axhline(0,color="black",alpha=.2,lw=.75)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
        ax.legend(loc="lower center",bbox_to_anchor=(.5,1.07),frameon=False,ncol=4,fontsize=7.7)
        fig.subplots_adjust(left=.11,right=.985,bottom=.15,top=.76)
        out=OUT/f"{scope}_{stat}.png"
        fig.savefig(out,facecolor="white")
        plt.close(fig)
        with Image.open(out) as image:
            assert image.size==(1500,600)


def run():
    OUT.mkdir(exist_ok=True)
    a=HERE/"resolution_replication"/"physical_leads.csv.gz"
    b=HERE/"numerical_refit"/"physical_leads.csv.gz"
    original=pd.read_csv(a,low_memory=False)
    shifted=pd.read_csv(b,low_memory=False)
    collected=[]
    for scope,t,d in (
            ("measured_original",original,MEASURED),
            *((k,g,NUMERICAL) for k,g in shifted.groupby("scope") if k!="measured_original")):
        aligned=curves(t,d)
        panels(aligned,scope,d)
        collected.append(aligned.assign(scope=scope))
    pd.concat(collected,ignore_index=True).to_csv(OUT/"plotted_points.csv",index=False)
    save(OUT,code=filestamp(__file__),measured=filestamp(a),numerical=filestamp(b),leads=20,pixels=[1500,600])


if __name__=="__main__":
    run()
