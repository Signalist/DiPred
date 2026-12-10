"""Render all physical forecast leads and compare agreement against true error."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cadence_data import HERE
sys.path.insert(0,str(HERE.parent/"support_match"))
from plot_support import render

DISPLAY={
    "native":"Native DiPred", "simple_refit":"SimpleRes", "strong_direct":"Strong direct",
    "linear":"Released linear", "fixed_H":"Fixed history", "prior_final":"Prior native field",
    "ordinary_ridge":"Ordinary ridge", "erm":"Ordinary neural", "paired":"Paired regret",
    "agreement":"Shared-time agreement", "history":"History-only refit"
}

def run(output):
    figures=output/"figures"
    figures.mkdir(exist_ok=True)
    curves=pd.read_csv(output/"curves.csv")
    for (role,domain,rate),part in curves.groupby(["role","domain","rate"]):
        t=part.groupby(["lead","arm"]).mse.mean().unstack()
        labels={k:v for k,v in DISPLAY.items() if k in t and t[k].notna().all()}
        render(t,labels,figures/f"{role}_{domain}_rate{rate}")
    raw=pd.read_csv(output/"shared_snapshots.csv.gz")
    names=[n for n in ("fixed_H","prior_final","erm","paired","window","shuffled","agreement","history") if n in raw.arm.unique()]
    by_file=raw[raw.arm.isin(names)].groupby(["domain","file","arm"])[
        ["shared_disagreement","shared_rate1_mse","shared_rate2_mse"]].mean()
    average=by_file.groupby(level=["domain","arm"]).mean()
    for k in average:
        average[k]/=average[k].unstack().fixed_H.reindex(average.index.get_level_values("domain")).to_numpy()
    macro=average.groupby(level="arm").mean().reindex(names)
    macro.to_csv(output/"shared_snapshot_relative.csv")
    labels=[DISPLAY.get(n,n.replace("_"," ").capitalize()) for n in names]
    macro.index=labels
    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    macro.rename(columns={"shared_disagreement":"Between forecasts","shared_rate1_mse":"To truth · cadence 1",
                          "shared_rate2_mse":"To truth · cadence 2"}).plot.bar(ax=ax,rot=20,color=["#416F9F","#BD694A","#49947E"])
    ax.axhline(1.,color="0.3",lw=.8)
    ax.set(xlabel="",ylabel="Shared-time MSE / fixed history")
    ax.legend(frameon=False,fontsize=8)
    ax.grid(axis="y",alpha=.2)
    fig.savefig(figures/"shared_time_mse.png",dpi=150)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=HERE)
    run(p.parse_args().output)
