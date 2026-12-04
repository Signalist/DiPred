"""Plots of official causal forecasts. Retrospective subset variance has a separate figure."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import OUT

def load(name):return pd.read_csv(OUT/name)
def finish(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/name,dpi=170,bbox_inches="tight")
    plt.close(fig)

def main():
    m=load("matrix.csv").query("back=='dipred'").set_index(["role","phase"])
    fig,ax=plt.subplots(1,2,figsize=(9,3.7))
    for role in ("dev","test"):
        row=m.loc[role,"age_common"]
        arms=["recent","delayed4","delayed8"]
        ax[0].plot([2.5,6.5,10.5],(row[arms]-row["recent"])*1e6,"o-",label=role)
        ax[0].axhline((row["spread"]-row["recent"])*1e6,ls=":",lw=1,color=ax[0].lines[-1].get_color())
        row=m.loc[role,"span_common"]
        ax[1].plot([3,4,7,13],(row[["span3","span4","span7","span13"]]-row["span4"])*1e6,"o-",label=role)
    ax[0].set(xlabel="Mean age of four support windows",ylabel="MSE minus recent (×10⁻⁶)",title="Dotted lines: four spread samples")
    ax[1].set(xlabel="Samples at mean age 7, span 12",ylabel="MSE minus four samples (×10⁻⁶)")
    for a in ax:a.legend(frameon=False)
    finish(fig,"age-count.png")
    u=load("update-files.csv.gz").query("back=='dipred' and phase=='warm'")
    fig,ax=plt.subplots(figsize=(5.6,4))
    for arm in ["single","joint_recent","prefix_all","query_trained"]:
        s=u[u.arm==arm]
        ax.scatter(s.last_change_last_sample*1e6,s.last_change_next*1e6,label=arm,alpha=.7,s=15)
    ax.axhline(0,color=".5",lw=.7);ax.axvline(0,color=".5",lw=.7)
    ax.set(xlabel="Last revealed window: gain from weight change (×10⁻⁶)",ylabel="Next issued window: gain (×10⁻⁶)")
    ax.legend(frameon=False);finish(fig,"update-effect.png")
    lead=load("leads.csv").query("back=='dipred'").groupby(["role","lead","arm"]).mse.mean().unstack()
    fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for role,a in zip(("dev","test"),axs):
        tab=lead.loc[role]*1e6
        for arm in ["base_full","site","single","joint_recent","prefix_all","query_trained","full3"]:
            a.plot(tab.index,tab[arm],label=arm,lw=1.4)
        a.set(title=role,xlabel="Forecast lead",xticks=[1,5,10,15,20])
    axs[0].set_ylabel("Physical MSE (×10⁻⁶)");axs[1].legend(fontsize=7)
    finish(fig,"lead-mse.png")
    c=load("conditions.csv.gz").query("back=='dipred' and phase=='warm' and arm=='query_trained'")
    fig,axs=plt.subplots(2,2,figsize=(10,6))
    for channel,row in zip(["u","v"],axs):
        for comp,a in zip(["mean","dynamic"],row):
            s=c[(c.channel==channel)&(c.component==comp)].sort_values("re")
            xx=np.arange(len(s))
            for offset,(var,vals) in enumerate([("A",s.A),("Q",s.Q),("A−Q",s.A-s.Q)]):
                a.bar(xx+(offset-1)*.22,vals*1e6,width=.21,label=var)
            a.set(title=f"{channel} / {comp}",xticks=xx,xticklabels=s.re.astype(int),ylabel="vs fixed ridge (×10⁻⁶)")
    axs[0,0].legend(frameon=False,fontsize=8)
    finish(fig,"channel-components.png")
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for arm in ["single","joint_recent","prefix_all","query_trained","site","full3"]:
        s=m.loc["test"].loc[["early","middle","late"]]
        axs[0].plot([1,2,3],100*(1-s[arm]/s.base_full),"o-",label=arm)
    axs[0].set(xticks=[1,2,3],xticklabels=["2–5","6–15","16–30"],xlabel="Issue windows",ylabel="MSE gain vs fixed ridge (%)")
    axs[0].legend(fontsize=7)
    t=load("cost.csv").groupby("arm")[["issue_ms","pre_issue_fit_ms","reveal_ms"]].median()
    t.plot.barh(stacked=True,ax=axs[1]);axs[1].set(xlabel="Median readout time (ms)",ylabel="")
    axs[1].legend(fontsize=7)
    finish(fig,"phases-cost.png")
    fig,axs=plt.subplots(1,3,figsize=(10,3.4))
    for role,a in zip(["val","dev","test"],axs):
        z=load(f"posthoc-subset-{role}.csv.gz").groupby("count").mean(numeric_only=True)
        a.plot(z.index,(z.risk-z.risk.iloc[-1])*1e6,"o-",label="excess risk")
        a.plot(z.index,z.subset_variance*1e6,"s--",label="subset variance")
        a.set(title=role,xlabel="Samples at mean age 7",ylabel="Physical MSE (×10⁻⁶)")
    axs[0].legend(fontsize=7)
    finish(fig,"posthoc-subset-variance.png")

if __name__=="__main__":main()
