"""Plot two real 20-frame curves for each original numerical or measured cadence."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from fit_phase import save, trusted
from score_innovation_assay import files
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
OUT=HERE/"figures"
LABELS={"native":("Native","#777777"),"simple_refit":("SimpleRes","#946baa"),
        "native_anchor":("Native-dependent reference","#252525"),"older_strong":("Released older readout","#64462b"),
        "known_inherited":("Strong inherited-Native readout","#64462b"),"measured_mean":("Frozen measured specialist","#64462b"),
        "local_raw":("Local mixture, observed-only","#0b76a6"),"local_signed":("Local mixture, signed error","#478d6d"),
        "source_local":("Source-fitted local mixture","#ac6e2e"),"frozen_direct":("Frozen direct measured","#252525"),
        "parallel_direct":("Direct local residual","#bd5e4f"),"projected_residual":("Separated local residual","#706bb1"),
        "direct_raw":("Observed-only residual","#447ba0"),"direct_signed":("Signed-backtest residual","#bd5e4f"),
        "direct_shifted":("Shifted-backtest residual","#478d6d"),"mixed_direct_motion":("Released motion specialist","#706bb1")}


def render(data,tag,extra):
    selected=data[data.checkpoint.eq(384)]
    n=["scope","rate","lead","arm"]
    eq=files(selected,n,["mse"]).groupby(level=n).mean().reset_index()
    base=eq[eq.arm.eq("native")][n[:-1]+["mse"]].rename(columns={"mse":"native_mse"})
    eq=eq.merge(base,on=n[:-1],validate="many_to_one")
    eq["gain"]=100*(1-eq.mse/eq.native_mse)
    eq.to_csv(OUT/f"{tag}_curves.csv",index=False)
    count=0
    for (scope,rate),unit in eq.groupby(["scope","rate"]):
        for metric,ylabel in (("mse","Physical velocity MSE"),("gain","MSE reduction vs Native (%)")):
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            arms=(*extra,*("older_strong","known_inherited","measured_mean"))
            for arm in dict.fromkeys(arms):
                q=unit[unit.arm.eq(arm)].sort_values("lead")
                if q.empty:
                    continue
                assert q.lead.tolist()==list(range(1,21))
                name,color=LABELS[arm]
                ax.plot(q.lead,q[metric],label=name,color=color,lw=1.45,marker="o",ms=2)
            if metric=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,color="#999999",lw=.6)
            ax.set(xlabel="Forecast frame",ylabel=ylabel,xticks=[1,5,10,15,20],xlim=(.8,20.2))
            ax.grid(axis="y",alpha=.2)
            ax.legend(ncol=2,frameon=False,fontsize=8)
            p=OUT/f"{tag}_{scope}_rate{rate}_{metric}.png"
            fig.savefig(p,dpi=150)
            plt.close(fig)
            with Image.open(p) as x:
                assert x.size==(1500,600)
            count+=1
    return count


def run():
    for root in ("results","spatial_competitor","strong_measured/replication"):
        trusted(HERE/root,"leads.csv.gz")
    OUT.mkdir(exist_ok=True)
    q=pd.read_csv(HERE/"results"/"leads.csv.gz")
    t=pd.read_csv(HERE/"spatial_competitor"/"leads.csv.gz")
    w=pd.concat((q,t[t.arm.eq("source_local")]),ignore_index=True)
    path=HERE/"strong_measured"/"replication"/"leads.csv.gz"
    stronger=pd.read_csv(path)
    initial=render(w,"reference",("native","simple_refit","native_anchor","source_local","local_signed",
                                  "parallel_direct","projected_residual"))
    again=render(stronger,"strong",("native","frozen_direct","direct_raw","direct_signed",
                                    "direct_shifted","mixed_direct_motion"))
    assert initial==16 and again==8
    save(OUT,code=filestamp(__file__),plots=initial+again,leads=20,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
