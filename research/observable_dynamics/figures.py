"""Publication figures from scored trajectories only; all curves use measured leads."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import OUT

FIG=OUT/"figures"
FIG.mkdir(exist_ok=True)
COL=["#234e70","#d16835","#428578","#795c92","#9c334c","#6b7280"]
plt.rcParams.update({"figure.dpi":130,"axes.spines.top":False,"axes.spines.right":False,"font.size":9})


def save(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/name,dpi=180,bbox_inches="tight")
    plt.close(fig)


def main():
    df=pd.read_csv(OUT/"transition.csv.gz").query("role=='calibration' and kind=='stencil'")
    fig,axs=plt.subplots(1,2,figsize=(9.4,3.3))
    for i,(k,label) in enumerate([(1,"every frame"),(4,"every 4"),(8,"every 8"),(20,"first only"),(0,"inferred only")]):
        r=df[df.interval==k].groupby("lead")[["mse","base"]].mean()
        axs[0].plot(r.index,100*(1-r.mse/r.base),".-",lw=1.2,color=COL[i],label=label)
    axs[0].axhline(0,color=".6",lw=.7);axs[0].set(xlabel="Forecast lead",ylabel="MSE reduction vs SimpleRes (%)",title="Residual-state refresh");axs[0].legend(fontsize=7,ncol=2)
    ranks=pd.concat([pd.read_csv(p) for p in OUT.glob("ranks-*.csv.gz")]).query("role=='calibration' and arm=='transport'")
    for i,mode in enumerate(["energy","predictable"]):
        r=ranks[ranks.basis==mode].groupby("rank")[["mse","base","oracle"]].mean()
        axs[1].plot(r.index,100*(1-r.mse/r.base),"o-",color=COL[i],label=mode)
    axs[1].set(xticks=[1,4,12],xlabel="Output rank (velocity and lead)",ylabel="MSE reduction vs SimpleRes (%)",title="Inference with legal features");axs[1].legend()
    save(fig,"state.png")
    paired=pd.read_csv(OUT/"mechanism-paired.csv")
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.3))
    roles=["test","cylinder","reserve","gap"]
    labels=["Foil","Controlled cyl.","Cylinder","Cylinder gap"]
    for i,variant in enumerate(["simple/4","simple/12"]):
        g=paired[(paired.experiment=="spatial_span")&(paired.condition==variant)].set_index("role").loc[roles]
        axes[0].errorbar(np.arange(4)+.07*(2*i-1),g.gain,yerr=np.stack([g.gain-g.lo,g.hi-g.gain]),
                         fmt="o",capsize=3,color=COL[i],label=variant.split("/")[1]+" modes")
    for i,variant in enumerate(["0","20","4","1"]):
        g=paired[(paired.experiment=="state")&(paired.condition==variant)].set_index("role").loc[roles]
        axes[1].errorbar(np.arange(4)+.065*(2*i-3),g.gain,yerr=np.stack([g.gain-g.lo,g.hi-g.gain]),
                         fmt="o",capsize=2,color=COL[i],label={"0":"Inferred","20":"First only","4":"Every 4","1":"Every 1"}[variant])
    for ax in axes:
        ax.set(xticks=range(4),xticklabels=labels);ax.tick_params(axis="x",labelrotation=15);ax.legend(fontsize=7);ax.axhline(0,lw=.6,color=".6")
    axes[0].set_ylabel("E captured by history span (%)")
    axes[1].set_ylabel("Late residual MSE reduction (%)")
    save(fig,"geometry-boundary.png")
    q=pd.read_csv(OUT/"clock-reset.csv.gz")
    fig,axs=plt.subplots(1,3,figsize=(11,3.3),sharey=True)
    for ax,method in zip(axs,["episode_plain","transport-mixed","spectral-shared"]):
        for i,((measured,restart),g) in enumerate(q[q.name==method].groupby(["measured","restart"])):
            v=g.groupby("block").mse.mean()*1e6
            ax.plot(v.index,v,"o-",ms=3,label=("measured" if measured else "issued")+(" / restart" if restart else " / continue"),color=COL[i])
        ax.set(title=method,xlabel="Block following replacement",xticks=[5,6,7,8,9])
    axs[0].set_ylabel("Physical MSE × 1e6");axs[-1].legend(fontsize=7)
    save(fig,"clock.png")
    q=pd.read_csv(OUT/"blocks.csv").query("role=='test' and task=='unobserved'")
    fig,axs=plt.subplots(1,3,figsize=(11,3.2))
    for i,name in enumerate(["raw","simple","episode_plain","spectral-shared","age-learned"]):
        g=q[q.method==name].groupby("block").mean(numeric_only=True)
        for ax,v in zip(axs,[g["mean"]*1e6,g.dynamic*1e6,100*g.pred_fluctuation/g.truth_fluctuation]):
            ax.plot(g.index,v,".-",color=COL[i],label=name)
    for ax,label in zip(axs,["Mean error × 1e6","Dynamic error × 1e6","Predicted / true fluctuation (%)"]):
        ax.set(xlabel="Unobserved forecast block",ylabel=label,xticks=[1,3,5,7,9])
    axs[-1].legend(fontsize=7)
    save(fig,"rollout.png")
    fig,axs=plt.subplots(1,3,figsize=(11,3.3))
    for idx,role in enumerate(["test","cylinder","reserve","gap"]):
        def curve(name):
            parts=[]
            for f in sorted(OUT.glob(f"score_{role}_unobserved_{name}_*.npz")):
                with np.load(f) as z:
                    v=z["frame"][...,0]
                    parts.append(np.stack([v[z["files"]==k].mean((0,2)).reshape(-1) for k in np.unique(z["files"])]))
            return np.mean(parts,axis=(0,1))
        a,ref=curve("age-learned"),curve("episode_plain")
        axs[0].plot(np.arange(1,181),100*(1-a/ref),color=COL[idx],lw=1,label=role)
    axs[0].axhline(0,color=".65",lw=.7);axs[0].set(xlabel="Unobserved lead",ylabel="Gain vs CL (%)");axs[0].legend(fontsize=7)
    q=pd.read_csv(OUT/"aggregate.csv").query("role=='test' and task=='unobserved'").set_index("method")
    cols=["mean","temporal_1_3","temporal_4_10"]
    methods=["simple","episode_plain","spectral-shared","age-learned"]
    for idx,m in enumerate(methods):
        axs[1].bar(np.arange(3)+(idx-1.5)*.18,q.loc[m,cols].values*1e6,.18,color=COL[idx],label=m)
        axs[2].bar(np.arange(3)+(idx-1.5)*.18,q.loc[m,["spatial_high","dynamic_amplitude","dynamic_phase"]].values*1e6,.18,color=COL[idx])
    axs[1].set(xticks=[0,1,2],xticklabels=["DC","1–3","4–10"],ylabel="Temporal band MSE × 1e6");axs[1].legend(fontsize=6)
    axs[2].set(xticks=[0,1,2],xticklabels=["High k","Amplitude","Phase"],ylabel="Physical MSE × 1e6")
    save(fig,"lead-spectrum.png")
    z=np.load(OUT/"example-block9.npz")
    p,y=z["prediction"][1],z["truth"][1]
    fig,axs=plt.subplots(2,3,figsize=(8.5,3.5))
    lim=np.quantile(np.abs(np.stack([p,y])),.99)
    for row,(a,label) in enumerate([(y,"Measured"),(p,"Transport-mixed")]):
        for col,k in enumerate([0,9,19]):
            axs[row,col].imshow(a[k],cmap="RdBu_r",vmin=-lim,vmax=lim,interpolation="none")
            axs[row,col].set(xticks=[],yticks=[],title=f"{label}, lead {161+k}")
    fig.suptitle(f"Calibration {z['file_id'].item()}, origin {int(z['start'])}, transverse velocity")
    save(fig,"field.png")


if __name__=="__main__":main()
