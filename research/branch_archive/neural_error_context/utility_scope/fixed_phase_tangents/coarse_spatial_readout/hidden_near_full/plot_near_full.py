"""Render complete observed lead metrics for half-source and near-full refits."""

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
ARMS={
    "native":("Native","#67677b",":"),
    "simple_refit":("SimpleRes","#a47b57",":"),
    "published_hidden":("Frozen strong hidden","#1e5692","-"),
    "half_parallel_raw":("Half-source raw","#706798","--"),
    "half_recurrent_fresh":("Half-source fresh state","#ba7b6b","--"),
    "parallel_raw":("Near-full raw","#11786e","-"),
    "recurrent_fresh":("Near-full fresh state","#bd4946","-"),
}


def run():
    file=HERE/"refits"/"physical_leads.csv.gz"
    data=pd.read_csv(file,low_memory=False).query('checkpoint==384 and role=="held" and arm in @ARMS')
    origins=data.groupby(["arm","file","lead"],as_index=False).mse.mean()
    curve=origins.groupby(["arm","lead"],as_index=False).mse.mean()
    base=curve.query('arm=="native"')[["lead","mse"]].rename(columns={"mse":"native"})
    curve=curve.merge(base,on="lead",validate="many_to_one")
    assert curve.groupby("arm").lead.apply(lambda x:list(x)==list(range(1,21))).all()
    curve["gain"]=100*(1-curve.mse/curve.native)
    OUT.mkdir(exist_ok=True)
    for column,title in (("mse","Physical velocity MSE"),("gain","MSE reduction vs Native (%)")):
        fig, ax=plt.subplots(figsize=(10,4),dpi=150)
        for k,(label,color,style) in ARMS.items():
            v=curve[curve.arm.eq(k)]
            ax.plot(v.lead,v[column],label=label,color=color,lw=1.8,ls=style,marker="o",ms=2.2)
        ax.set_title("Measured held groups / source anchor strength comparison",loc="left",weight="semibold")
        ax.set(xlabel="Forecast lead (frames)",ylabel=title,xticks=np.arange(1,21),xlim=(.65,20.35))
        if column=="mse":
            ax.set_yscale("log")
        else:
            ax.axhline(0,color="black",lw=.65,alpha=.2)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
        ax.legend(loc="lower center",bbox_to_anchor=(.5,1.07),ncol=4,fontsize=8,frameon=False)
        fig.subplots_adjust(left=.11,right=.985,bottom=.15,top=.76)
        output=OUT/f"{column}.png"
        fig.savefig(output,facecolor="white")
        plt.close(fig)
        with Image.open(output) as img:
            assert img.size==(1500,600)
    curve.to_csv(OUT/"plotted_points.csv",index=False)
    save(OUT,code=filestamp(__file__),source=filestamp(file),leads=20,pixels=[1500,600])


if __name__=="__main__":
    run()
