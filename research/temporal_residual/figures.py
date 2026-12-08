"""Scientific figures from versioned per-file and per-lead physical measurements."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .data import OUT,read

plt.rcParams.update({"figure.dpi":120,"savefig.dpi":165,"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
colors={"residual":"#343d53","predicted":"#b55421","remaining":"#237c89","raw":"#59647a","simple":"#cb7439","chosen":"#007a76"}
labels={"residual":"True residual","predicted":"SimpleRes output","remaining":"Remaining error"}
FIG=OUT/"figures"


def save(fig,name):
    fig.savefig(FIG/name,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def geometry():
    z=pd.read_csv(OUT/"cosine-calibration.csv.gz")
    m=z.groupby(["signal","view","lead","other"]).cosine.mean()
    fig,axs=plt.subplots(2,3,figsize=(9,5.7),constrained_layout=True)
    for j,sig in enumerate(labels):
        for i,v in enumerate(("full","dynamic")):
            ax=axs[i,j];p=m.loc[sig,v].unstack().values
            im=ax.imshow(p,origin="lower",vmin=-1,vmax=1,cmap="RdBu_r",extent=[.5,20.5,.5,20.5])
            ax.set(xticks=[1,5,10,15,20],yticks=[1,5,10,15,20])
            if i==0: ax.set_title(labels[sig])
            if i==1: ax.set_xlabel("Forecast lead")
            if j==0: ax.set_ylabel(("Full signal" if i==0 else "Time-centered signal")+"\nForecast lead")
    fig.colorbar(im,ax=axs,label="Spatial cosine",shrink=.8)
    save(fig,"similarity.png")
    fig,axs=plt.subplots(2,2,figsize=(9,6.1),constrained_layout=True)
    z["lag"]=(z.lead-z.other).abs()
    for sig in labels:
        a=z.query("view=='full' and signal==@sig").groupby(["file","lag"]).cosine.mean().unstack()
        axs[0,0].plot(a.columns,a.mean(),label=labels[sig],c=colors[sig])
    axs[0,0].set(xlabel="Temporal separation (frames)",ylabel="Spatial cosine",title="A   Separation and similarity")
    axs[0,0].legend(frameon=False,fontsize=8)
    power=pd.read_csv(OUT/"spatial-spectrum-calibration.csv").groupby(["signal","radial_bin"]).power.mean()
    for sig in labels:
        p=power[sig]
        axs[0,1].semilogy((p.index+.5)/16,p.values,label=labels[sig],c=colors[sig])
    axs[0,1].set(xlabel="Spatial frequency (cycles / grid cell)",ylabel="Mean squared velocity per bin",title="B   Spatial energy spectrum")
    fr=pd.read_csv(OUT/"diagnostic-leads-calibration.csv.gz").query("view=='full'").groupby(["signal","lead"]).mse.mean()
    for sig in ("residual","remaining"):
        axs[1,0].plot(fr[sig].index,fr[sig]*1e4,label=labels[sig],c=colors[sig],marker=".",ms=3)
    axs[1,0].set(xlabel="Forecast lead",ylabel="Physical MSE × 10⁴",title="C   Error after correction")
    axs[1,1].plot(fr["residual"].index,100*(1-fr["remaining"]/fr["residual"]),c=colors["predicted"],marker=".",ms=3)
    axs[1,1].axhline(0,c="gray",lw=.7)
    axs[1,1].set(xlabel="Forecast lead",ylabel="MSE reduction vs backbone (%)",title="D   SimpleRes correction rate")
    save(fig,"source-diagnostics.png")
    z=pd.read_csv(OUT/"relationships.csv").query("role=='calibration'")
    probes=pd.read_csv(OUT/"conditional-probes.csv.gz").query("role=='calibration'").groupby(["kind","lag"]).mse.mean().unstack()
    fig,axs=plt.subplots(1,3,figsize=(11,3.05),constrained_layout=True)
    for f,g in z.groupby("group"):
        axs[0].scatter(g.lag1,100*g.gain,s=10,alpha=.65,label="Nominal Re "+str(f))
    axs[0].set(xlabel="Lag-one remaining-error cosine",ylabel="Conditional decoder gain (%)",title="A   Across trajectories");axs[0].legend(frameon=False,fontsize=7)
    a=z[["lag1","gain"]]-z.groupby("file")[["lag1","gain"]].transform("mean")
    axs[1].scatter(a.lag1,100*a.gain,c="#237c89",s=10,alpha=.65)
    axs[1].set(xlabel="Within-file cosine deviation",ylabel="Within-file gain deviation (pp)",title="B   After centering by file")
    for k,l in (("other_prediction","Other issued frame"),("oracle","True prior error (oracle)"),("oracle_swapped","Swapped oracle")):
        axs[2].plot(probes.columns,100*(1-probes.loc[k]/probes.loc["local"]),marker="o",label=l)
    axs[2].set(xlabel="Lag (frames)",ylabel="Gain vs local probe (%)",title="C   Additional predictive value",xticks=[1,3,6]);axs[2].legend(frameon=False,fontsize=7)
    save(fig,"conditional-predictability.png")


def confirmed():
    chosen=read(OUT/"lock.json")["winner"]
    fig,axs=plt.subplots(2,3,figsize=(11,6),constrained_layout=True)
    for i,role in enumerate(("test","cylinder")):
        z=pd.read_csv(OUT/f"summary-{role}-leads.csv.gz")
        for j,(task,title) in enumerate((("short","20 → 20"),("unobserved","20 → 180, unobserved"),("lttta","20 → 180, LTTTA"))):
            ax=axs[i,j]
            for m,label,c in (("raw","Frozen backbone","raw"),("simple","SimpleRes","simple"),(chosen[task],"Locked method","chosen")):
                v=z[(z.task==task)&(z.name==m)].groupby("lead").mse.mean()
                if j>0:
                    v=v.groupby((v.index-1)//20+1).mean()
                ax.plot(v.index,v.values,label=label,color=colors[c],marker="." if j else None)
            ax.set_title(("Foil test" if i==0 else "Cylinder transfer")+" · "+title)
            ax.set_xlabel("Window" if j else "Forecast lead")
            if j==0: ax.set_ylabel("Physical MSE")
            if j: ax.set_xticks([1,3,5,7,9])
            ax.ticklabel_format(axis="y",style="sci",scilimits=(0,0))
            if i==0 and j==0: ax.legend(frameon=False,fontsize=8)
    save(fig,"confirmation.png")
    z=pd.read_csv(OUT/"summary-test-leads.csv.gz")
    fig,axs=plt.subplots(1,3,figsize=(11,3.15),constrained_layout=True)
    for ax,(task,model) in zip(axs,chosen.items()):
        d=z[z.task==task].groupby(["name","lead"]).mse.mean().unstack(0)
        for ref in ("simple","raw"):
            ax.plot(d.index,100*(1-d[model]/d[ref]),label="vs "+ref,color=colors[ref],lw=1.25)
        ax.axhline(0,color="gray",lw=.7);ax.set(xlabel="Physical forecast lead",title=task)
        if task=="short": ax.set_ylabel("MSE reduction (%)");ax.legend(frameon=False)
    save(fig,"correction-rates.png")


if __name__=="__main__":
    import sys
    FIG.mkdir(exist_ok=True)
    geometry()
    if "confirmed" in sys.argv: confirmed()
