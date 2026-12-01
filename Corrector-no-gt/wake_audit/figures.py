"""Generate manuscript figures directly from paired condition estimates and measured latency."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
DATA=HERE/"results"
OUT=HERE/"paper"
TEAL="#087e83"
BLUE="#39577b"
RED="#b85235"


def mean_fields(df, variables):
    # Equal origins within a file and equal files within a condition.
    groups=list(variables)+["condition","file"]
    return df.groupby(groups).mse.mean().groupby(level=groups[:-1]).mean().groupby(level=list(variables)).mean()


def make():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":8,"axes.spines.right":False,"axes.spines.top":False,
                         "pdf.fonttype":42,"axes.labelsize":8,"figure.constrained_layout.use":True})
    clock=pd.read_csv(DATA/"clock_contrasts.csv")
    raw=pd.read_csv(DATA/"interventions_forced_test.csv.gz")
    score=mean_fields(raw.query("intervention=='cadence' and span=='common_4s'"),["stride","arm"]).unstack()
    rc=mean_fields(pd.read_csv(DATA/"reclock_forced_test.csv.gz"),["stride","history","future","arm"]).unstack()
    fig,ax=plt.subplots(1,2,figsize=(6.74,2.48))
    ax[0].axhline(0,color=".55",lw=.8)
    ax[0].plot(np.log2(score.index),100*(1-score.handoff/score["mean"]),"-o",color=RED,label="Frame-index clocks")
    matched=rc.xs(("source","source"),level=["history","future"])
    ax[0].plot(np.log2(matched.index),100*(1-matched.handoff/score["mean"].reindex(matched.index)),"-s",color=TEAL,label="Both model clocks aligned")
    ax[0].set(xticks=range(5),xticklabels=[1,2,4,8,16],xlabel="Observation stride",ylabel="Skill vs raw prefix mean (%)",title="A   Frozen neural handoff")
    ax[0].legend(frameon=False,fontsize=7)
    for (h,f),label,color,mark in [(("physical","physical"),"Both clocks",TEAL,"o"),(("physical","index"),"Retrieval only",BLUE,"s"),(("index","physical"),"Readout only",RED,"^")]:
        a=clock.query("cohort=='forced_test' and span=='common_4s' and history==@h and future==@f and base_history=='index' and base_future=='index'").sort_values("stride")
        ax[1].plot(np.log2(a.stride),a.gain,"-"+mark,label=label,color=color)
    ax[1].axhline(0,color=".55",lw=.8);ax[1].set(xticks=range(5),xticklabels=[1,2,4,8,16],xlabel="Observation stride",ylabel="Skill vs both clocks indexed (%)",title="B   Same 1,769 donor endpoints")
    ax[1].legend(frameon=False,fontsize=7)
    fig.savefig(OUT/"clocks.pdf");plt.close(fig)
    c=pd.read_csv(DATA/"by_condition.csv.gz",dtype={"condition":str}).query("lo==1 and hi==200")
    cohorts=[("forced_test","Source, historical"),("historical","Tank, historical"),("sealed","Tank, preregistered")]
    fig,axes=plt.subplots(1,3,figsize=(6.74,2.55),sharey=True)
    for ax,(cohort,title) in zip(axes,cohorts):
        d=c[c.cohort==cohort].pivot(index="condition",columns="arm",values="mse")
        ax.set_title(title,fontsize=9);ax.axhline(0,color=".5",lw=.7)
        if len(d):
            for _,row in d.iterrows():
                ax.plot([0,1,2],100*(1-row.handoff/row[["full","mean","local_handoff"]]),color=".72",lw=.6,marker=".",ms=2.5)
            ax.plot([0,1,2],100*(1-d.handoff.mean()/d[["full","mean","local_handoff"]].mean()),"-o",color=TEAL,lw=2,ms=4)
        ax.set_xticks([0,1,2],["Full FNO","Mean","Local swap"],fontsize=7)
    axes[0].set_ylabel("Neural handoff skill (%)")
    fig.savefig(OUT/"comparators.pdf");plt.close(fig)
    curves=pd.read_csv(DATA/"accuracy_cost_curve.csv").query("tag=='forced_test'")
    fig,axes=plt.subplots(1,2,figsize=(6.74,2.65))
    for ax,H in zip(axes,[200,1200]):
        for family,col in [("handoff",BLUE),("small_handoff",TEAL)]:
            d=curves[(curves.horizon==H)&(curves.arm.str.match("^"+family+"(?:_|$)"))].sort_values("mean_calls")
            ax.plot(d.p50_ms,1000*d["mse"+str(H)],".-",color=col,alpha=.7,label="Wide schedules" if family=="handoff" else "Small schedules")
        for name,label,mark,col in [("anchor","Analog increment","D",RED),("open","Trained open","^",BLUE),("state","Conditional","P","#79518a")]:
            r=curves[(curves.horizon==H)&(curves.arm==name)].iloc[0]
            yy=1000*r["mse"+str(H)];ax.plot([r.p50_ms,r.p95_ms],[yy,yy],color=col,lw=1)
            ax.scatter([r.p50_ms],[yy],marker=mark,color=col,s=24,label=label)
        ax.set_xscale("log");ax.set(xlabel="Median trajectory latency (ms)",title=f"{H} future frames")
    axes[0].set_ylabel("Condition-mean MSE × 1,000")
    axes[1].legend(fontsize=6,frameon=False)
    fig.savefig(OUT/"cost.pdf");plt.close(fig)


if __name__=="__main__":make()
