"""Plot actual twenty-lead directional-pilot risks and relative Native corrections."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fit_phase import save
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
OUT=HERE/"figures"
ARMS={
    "native":("Native","#535b69",":"),
    "simple_refit":("SimpleRes","#98734f",":"),
    "ordinary_ridge":("Local ridge","#60996d","--"),
    "frozen_direct":("Frozen direct","#17648a","-"),
    "unrestricted":("Unrestricted head","#107a70","-"),
    "support_energy":("Energy control","#88829d","--"),
    "observed_orientation":("Observed motion","#a97629","--"),
    "shifted_orientation":("Shifted direction","#6b69a3","--"),
    "signed_orientation":("Aligned signed direction","#bc4341","-"),
}


def run():
    OUT.mkdir(exist_ok=True)
    file=HERE/"fit"/"leads.csv.gz"
    data=pd.read_csv(file,low_memory=False).query('checkpoint==384 and arm in @ARMS')
    fk=["scope","lead","arm","file"]
    curves=data.groupby(fk).mse.mean().reset_index().groupby(fk[:-1]).mse.mean().reset_index()
    native=curves.query('arm=="native"')[["scope","lead","mse"]].rename(columns={"mse":"native_mse"})
    curves=curves.merge(native,on=["scope","lead"],validate="many_to_one")
    curves["native_gain_pct"]=100*(1-curves.mse/curves.native_mse)
    assert curves.groupby(["scope","arm"]).lead.apply(lambda a: list(a)==list(range(1,21))).all()
    for scope, points in curves.groupby("scope"):
        for key, ylabel in (("mse","Physical velocity MSE"),("native_gain_pct","MSE reduction vs Native (%)")):
            fig, ax=plt.subplots(figsize=(10,4),dpi=150)
            for arm, (label,color,style) in ARMS.items():
                values=points[points.arm.eq(arm)]
                ax.plot(values.lead,values[key],label=label,color=color,ls=style,lw=1.6,marker="o",ms=2.2)
            if key=="mse":
                ax.set_yscale("log")
            ax.set(xlabel="Forecast lead (frames)",ylabel=ylabel,xticks=np.arange(1,21),xlim=(0.65,20.35))
            ax.set_title("Original measured groups" if scope=="measured_original" else "Expanded measured groups",
                         loc="left",weight="semibold")
            ax.grid(axis="y",alpha=.2)
            ax.spines[["right","top"]].set_visible(False)
            ax.legend(loc="lower center",bbox_to_anchor=(.55,1.06),ncol=3,frameon=False,fontsize=8)
            fig.subplots_adjust(left=.11,bottom=.15,right=.985,top=.71)
            fig.savefig(OUT/f"{scope}_{key}.png",facecolor="white")
            plt.close(fig)
    curves.to_csv(OUT/"plotted_points.csv",index=False)
    save(OUT,code=filestamp(__file__),physical_scores=filestamp(file),lead_count=20,pixels=[1500,600])


if __name__=="__main__":
    run()
