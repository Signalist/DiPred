"""Render exact 20-frame error curves from paired-reference score records."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from fit_phase import save, trusted
from score_innovation_assay import files
from stage_refinement_fields import filestamp


HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
ANCHOR = HERE.parent/"mixed_anchor_intervention"/"results"


def run():
    trusted(OUT,"leads.csv.gz")
    trusted(ANCHOR,"leads.csv.gz")
    results = pd.read_csv(OUT/"leads.csv.gz").query("checkpoint == 384")
    raw = pd.read_csv(ANCHOR/"leads.csv.gz").query('arm == "native" and seed == 42')
    keys = ["file","group","rate","origin","boundary","lead"]
    assert not raw.duplicated(keys).any()
    held = results.query('point == "strong" and arm == "original"')
    assert len(held.merge(raw,on=keys,validate="one_to_one"))==len(raw)==len(held)
    data = pd.concat((results,raw.assign(point="strong"),raw.assign(point="midpoint")),ignore_index=True)
    lanes = ["point","rate","lead","arm"]
    q = files(data,lanes,("mse",)).groupby(level=lanes).mean().reset_index()
    q = q.merge(q[q.arm.eq("native")][lanes[:-1]+["mse"]].rename(columns={"mse":"native_mse"}),
                on=lanes[:-1],validate="many_to_one")
    q["gain"] = 100*(1-q.mse/q.native_mse)
    output = OUT/"figures"
    output.mkdir(exist_ok=True)
    q.to_csv(output/"curves.csv",index=False)
    palette = {"native":("Native","#777777"),"frozen":("Fixed reference","#222222"),
               "original":("Original mixed reader","#ca7c00"),"paired":("Paired-reference reader","#00769e")}
    for (point,rate), section in q.groupby(["point","rate"]):
        for metric, ylabel in (("mse","Physical velocity MSE"),("gain","MSE reduction vs Native (%)")):
            fig,ax = plt.subplots(figsize=(10,4),constrained_layout=True)
            for arm,(name,color) in palette.items():
                d = section[section.arm.eq(arm)].sort_values("lead")
                assert d.lead.tolist()==list(range(1,21))
                ax.plot(d.lead,d[metric],label=name,color=color,lw=1.5,marker="o",ms=2)
            if metric=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,color="#777777",lw=.5)
            ax.set(xlabel="Forecast frame",ylabel=ylabel,xticks=[1,5,10,15,20],xlim=(.8,20.2))
            ax.grid(axis="y",alpha=.18)
            ax.legend(frameon=False,ncol=2)
            path = output/f"{point}_rate{rate}_{metric}.png"
            fig.savefig(path,dpi=150)
            plt.close(fig)
            with Image.open(path) as image:
                assert image.size==(1500,600)
    save(output,code=filestamp(__file__),physical_leads=20,images=8,new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    run()
