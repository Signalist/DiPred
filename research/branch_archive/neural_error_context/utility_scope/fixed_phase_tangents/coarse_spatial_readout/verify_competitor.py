"""Verify physical pairing and render the actual 20-lead comparator results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd

from fit_phase import save, trusted
from innovation_packets import NUM
from native_after_history import OUT as ANCHOR
from score_innovation_assay import files
from stage_refinement_fields import filestamp

from replay_spatial_competitor import HERE, OUT, FORECAST


COLORS={
    "native":("Native DiPred","#777777"),
    "simple_refit":("SimpleRes","#9465a7"),
    "frozen":("Strong reference","#252525"),
    "strong_space":("Strong reference + spatial comparator","#0072b2"),
    "strong_time":("Strong reference + temporal comparator","#d87900"),
}


def run():
    rec=trusted(OUT,"leads.csv.gz")
    trusted(OUT,"paired.csv")
    assert rec["code"]==filestamp(HERE/"replay_spatial_competitor.py")
    assert rec["coefficients"]==filestamp(FORECAST/"smoothing_scope"/"receipt.json")
    assert rec["anchor"]==filestamp(ANCHOR/"numeric"/"score"/"receipt.json")
    assert rec["new_native_denoises"]==rec["extra_training_updates"]==rec["new_confirmation_opened"]==0
    leads=pd.read_csv(OUT/"leads.csv.gz")
    k=["group","file","origin","boundary","rate","seed","lead"]
    assert not leads.duplicated(k+["arm"]).any()
    assert leads.groupby(k[:-1]+["arm"]).lead.nunique().eq(20).all()
    assert len(leads.loc[leads.arm.eq("frozen"),k[:-1]].drop_duplicates())==52
    np.testing.assert_allclose(leads.mse,leads.low+leads.high,atol=4e-9,rtol=8e-6)
    prev=ANCHOR/"numeric"/"score"
    trusted(prev,"leads.csv.gz")
    source=pd.read_csv(prev/"leads.csv.gz").query('arm=="frozen" and seed==42')
    compare=leads[leads.arm.eq("frozen")].merge(source,on=k,validate="one_to_one")
    assert len(compare)==1040 and compare.file.nunique()==13 and compare.group.nunique()==7
    np.testing.assert_allclose(compare.mse_x,compare.mse_y,atol=5e-9,rtol=8e-6)
    prior=NUM/"aligned_innovations"/"transfer"/"physical_leads.csv.gz"
    baselines=pd.read_csv(prior).query('arm in ["native","simple_refit"] and seed==42')
    refs=baselines[k+["arm","mse"]].merge(compare[k],on=k,validate="many_to_one")
    assert len(refs)==2080
    full=pd.concat([leads,refs],ignore_index=True)
    names=["rate","lead","arm"]
    plot=files(full,names,("mse",)).groupby(level=names).mean().reset_index()
    n=plot[plot.arm.eq("native")][["rate","lead","mse"]].rename(columns={"mse":"native_mse"})
    plot=plot.merge(n,on=["rate","lead"],validate="many_to_one")
    plot["correction_pct"]=100*(1-plot.mse/plot.native_mse)
    folder=OUT/"figures"
    folder.mkdir(exist_ok=True)
    plot.to_csv(folder/"curves.csv",index=False)
    for rate,z in plot.groupby("rate"):
        for metric,name in (("mse","Physical velocity MSE"),("correction_pct","MSE reduction vs Native (%)")):
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            for key,(label,color) in COLORS.items():
                p=z[z.arm.eq(key)].sort_values("lead")
                assert p.lead.tolist()==list(range(1,21))
                ax.plot(p.lead,p[metric],label=label,color=color,ls="--" if key=="frozen" else "-",
                        lw=1.5,marker="o",ms=2)
            ax.grid(axis="y",alpha=.2)
            ax.set(xlabel="Forecast frame",ylabel=name,xticks=[1,5,10,15,20],xlim=(.8,20.2))
            ax.legend(ncol=2,frameon=False,fontsize=8)
            dest=folder/f"rate{rate}_{metric}.png"
            fig.savefig(dest,dpi=150)
            plt.close(fig)
            with Image.open(dest) as im:
                assert im.size==(1500,600)
    save(folder,code=filestamp(__file__),run_receipt=filestamp(OUT/"receipt.json"),
         native_reference=filestamp(prior),figures=4,lead_count=20,windows=52,
         new_native_denoises=0,new_confirmation_opened=0)
    print("Match verified on 52 windows, 13 files and 7 groups. Four actual 20-lead figures written.")


if __name__=="__main__":
    run()
