"""Render numerical and measured scale ablations at their twenty actual score positions."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from fit_phase import save
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
OUT=HERE/"figures"
COLORS={
    "reference":("Frozen strong reference","#195585","-"),
    "global":("Global scale","#7d689e","--"),
    "local_input":("Local input scale","#147975","-"),
    "local_input_output":("Local input and output scale","#bb5044","-"),
    "permuted_scale":("Permuted scale","#a47744","--"),
}


def run():
    source=HERE/"scale_fit"/"physical_leads.csv.gz"
    orig=pd.read_csv(source,low_memory=False).query('checkpoint==384')
    file=orig.groupby(["scope","arm","file","lead"],as_index=False).mse.mean()
    d=file.groupby(["scope","arm","lead"],as_index=False).mse.mean()
    list_=d.query('arm=="reference"')[["scope","lead","mse"]].rename(columns={"mse":"reference_mse"})
    q=d.merge(list_,on=["scope","lead"],validate="many_to_one")
    assert q.groupby(["scope","arm"]).lead.apply(lambda a:list(a)==list(range(1,21))).all()
    q["delta_pct"]=100*(q.mse/q.reference_mse-1)
    OUT.mkdir(exist_ok=True)
    for scope,v in q.groupby("scope"):
        for metric,name in (("mse","Physical velocity MSE"),("delta_pct","MSE change vs frozen strong point (%)")):
            fig,ax=plt.subplots(figsize=(10,4),dpi=150)
            for arm,(label,c,ls) in COLORS.items():
                z=v[v.arm.eq(arm)]
                ax.plot(z.lead,z[metric],label=label,c=c,ls=ls,lw=1.8,marker="o",ms=2.4)
            ax.set(xlabel="Forecast lead (frames)",ylabel=name,xticks=np.arange(1,21),xlim=(.7,20.3))
            if metric=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,color="black",lw=.6,alpha=.25)
            ax.grid(axis="y",alpha=.19)
            ax.spines[["top","right"]].set_visible(False)
            ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,1.06),frameon=False,fontsize=8)
            ax.set_title(scope.replace("_"," ").capitalize(),loc="left",weight="semibold")
            fig.subplots_adjust(left=.12,right=.985,bottom=.16,top=.75)
            path=OUT/f"{scope}_{metric}.png"
            fig.savefig(path,facecolor="white")
            plt.close(fig)
            with Image.open(path) as img:
                assert img.size==(1500,600)
    q.to_csv(OUT/"plotted_points.csv",index=False)
    save(OUT,code=filestamp(__file__),source=filestamp(source),leads=20,pixels=[1500,600])


if __name__=="__main__":
    run()
