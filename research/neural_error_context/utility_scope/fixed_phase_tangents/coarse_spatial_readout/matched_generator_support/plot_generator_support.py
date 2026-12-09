"""Plot complete measured physical MSE and relative Native gain at every real lead."""

import argparse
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
NAMES={
    "native":("Native","#4b5461",":"),
    "simple_refit":("SimpleRes","#a98055",":"),
    "ordinary_ridge":("Local ridge","#15847e","--"),
    "base":("Frozen strong direct","#245483","-"),
    "amplitude":("Magnitude only","#796895","--"),
    "motion":("Observed motion","#b58c43","--"),
    "latest":("Latest-centred support","#b74c40","-"),
    "mean":("Mean-centred support","#6374a1","-"),
}

MOTION={
    "native":NAMES["native"], "simple_refit":NAMES["simple_refit"],
    "frozen_strong":NAMES["base"], "ordinary_ridge":NAMES["ordinary_ridge"],
    "full_motion":("Aligned motion", "#b74c40", "-"),
    "rolled_motion":("Rolled motion", "#967eaa", "--"),
    "published_hidden_recurrent":("Published hidden", "#087b6d", "-"),
    "published_expanded_motion":("Published motion", "#728da7", "--"),
}


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion",action="store_true")
    args=parser.parse_args()
    source=HERE/("motion_replication" if args.motion else "fit")/"leads.csv.gz"
    artifact=HERE/("motion_figures" if args.motion else "figures")
    styles=MOTION if args.motion else NAMES
    all_scores=pd.read_csv(source,low_memory=False)
    selection=all_scores if args.motion else all_scores.query('reference=="strong" and role=="held"')
    actual=selection.query('checkpoint==384 and arm in @styles')
    files=actual.groupby(["scope","file","lead","arm"],as_index=False).mse.mean()
    data=files.groupby(["scope","lead","arm"],as_index=False).mse.mean()
    native=data.query('arm=="native"')[["scope","lead","mse"]].rename(columns={"mse":"native_mse"})
    data=data.merge(native,on=["scope","lead"],validate="many_to_one")
    data["gain_pct"]=100*(1-data.mse/data.native_mse)
    assert data.groupby(["scope","arm"]).lead.apply(lambda x: list(x)==list(range(1,21))).all()
    artifact.mkdir(exist_ok=True)
    for scope, table in data.groupby("scope"):
        for column, ylabel in (("mse","Physical velocity MSE"),("gain_pct","MSE reduction vs Native (%)")):
            fig, ax=plt.subplots(figsize=(10,4),dpi=150)
            for arm,(name,color,style) in styles.items():
                vals=table[table.arm.eq(arm)]
                if not vals.empty:
                    ax.plot(vals.lead,vals[column],label=name,color=color,ls=style,lw=1.7,marker="o",ms=2.4)
            ax.set(xlabel="Forecast lead (frames)",ylabel=ylabel,xticks=np.arange(1,21),xlim=(.65,20.35))
            if column=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,color="black",alpha=.22,lw=.65)
            heading=("Original" if scope=="measured_original" else "Expanded")+" measured held groups"
            ax.set_title(heading,loc="left",weight="semibold")
            ax.spines[["right","top"]].set_visible(False)
            ax.grid(axis="y",alpha=.2)
            ax.legend(ncol=4,loc="lower center",bbox_to_anchor=(.5,1.07),frameon=False,fontsize=8)
            fig.subplots_adjust(left=.11,right=.985,bottom=.15,top=.76)
            path=artifact/f"{scope}_{column}.png"
            fig.savefig(path,facecolor="white")
            plt.close(fig)
            with Image.open(path) as im:
                assert im.size==(1500,600)
    data.to_csv(artifact/"plotted_points.csv",index=False)
    save(artifact,code=filestamp(__file__),physical_scores=filestamp(source),leads=20,pixels=[1500,600])


if __name__=="__main__":
    run()
