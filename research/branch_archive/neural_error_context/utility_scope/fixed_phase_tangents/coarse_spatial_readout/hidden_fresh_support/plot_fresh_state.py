"""Render each of the twenty scored original-measured lead positions in a 5:2 figure."""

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
STYLES={
    "native":("Native","#52566a",":"),
    "simple_refit":("SimpleRes","#aa7a5d",":"),
    "frozen_strong":("Previous strong direct","#1b7b82","--"),
    "published_hidden":("Frozen published hidden","#194a8e","-"),
    "parallel_raw":("Parallel raw","#8b72ae","--"),
    "parallel_motion":("Parallel observed motion","#a77342","--"),
    "parallel_fresh":("Parallel fresh signed","#187968","-"),
    "recurrent_fresh":("Recurrent fresh signed","#bb4846","-"),
}


def run():
    source=HERE/"fresh_state_fit"/"physical_leads.csv.gz"
    data=pd.read_csv(source,low_memory=False).query('arm in @STYLES and checkpoint==384 and role=="held"')
    per_file=data.groupby(["arm","lead","file"],as_index=False).mse.mean()
    scores=per_file.groupby(["arm","lead"],as_index=False).mse.mean()
    original=scores.query('arm=="native"')[["lead","mse"]].rename(columns={"mse":"native"})
    scores=scores.merge(original,on="lead",validate="many_to_one")
    assert scores.groupby("arm").lead.apply(lambda v:list(v)==list(range(1,21))).all()
    scores["native_gain_pct"]=100*(1-scores.mse/scores.native)
    OUT.mkdir(exist_ok=True)
    for col,name in (("mse","Physical velocity MSE"),("native_gain_pct","MSE reduction vs Native (%)")):
        fig,ax=plt.subplots(figsize=(10,4),dpi=150)
        for arm,(caption,color,style) in STYLES.items():
            vals=scores[scores.arm.eq(arm)]
            ax.plot(vals.lead,vals[col],label=caption,lw=1.7,ls=style,color=color,marker="o",ms=2.6)
        ax.set_title("Original measured groups / frozen hidden reference",loc="left",weight="semibold")
        ax.set(xlabel="Forecast lead (frames)",ylabel=name,xticks=np.arange(1,21),xlim=(.65,20.35))
        if col=="mse":
            ax.set_yscale("log")
        else:
            ax.axhline(0,color="black",alpha=.2,lw=.7)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(ncol=4,loc="lower center",bbox_to_anchor=(.51,1.07),frameon=False,fontsize=7.8)
        fig.subplots_adjust(left=.11,right=.985,bottom=.15,top=.76)
        path=OUT/f"{col}.png"
        fig.savefig(path,facecolor="white")
        plt.close(fig)
        with Image.open(path) as im:
            assert im.size==(1500,600)
    scores.to_csv(OUT/"plotted_points.csv",index=False)
    save(OUT,code=filestamp(__file__),physical_scores=filestamp(source),leads=20,pixels=[1500,600])


if __name__=="__main__":
    run()
