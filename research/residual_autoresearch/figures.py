"""Generate shareable figures from scored physical fields and off-line interventions."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .record import OUT,HERE,read

COLORS=["#176063","#c25128","#5a50a0","#708438","#5d6573"]


def main():
    figures=HERE/"figures";figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130})
    s=pd.read_csv(OUT/"oracle/state-leads.csv");s=s[s.role=="calibration"]
    fig,axes=plt.subplots(1,3,figsize=(13.5,3.8),constrained_layout=True)
    for ax,kind in zip(axes[:2],["S-NT","S-NR"]):
        for j,(v,label) in enumerate([(1,"Every frame"),(4,"Every fourth"),(20,"First only"),(0,"Legal")]):
            d=s[(s.kind==kind)&(s.refresh==v)];ax.plot(d.lead,d.repair,label=label,color=COLORS[j],lw=2 if v!=0 else 1.8,ls="--" if v==0 else "-")
        ax.axhline(0,c="0.7",lw=.8);ax.set(title={"S-NT":"One-step training","S-NR":"Autonomous training"}[kind],xlabel="Forecast lead",ylabel="Residual MSE reduction (%)",xticks=[1,5,10,15,20],ylim=(-40,104))
    axes[0].legend(fontsize=8)
    ax=axes[2]
    for j,kind in enumerate(["S-LT","S-LR","S-NT","S-NR"]):
        d=s[(s.kind==kind)&(s.refresh==0)];ax.semilogy(d.lead,np.maximum(d.perturbation_gain,1e-9),label=kind,color=COLORS[j])
    ax.set(title="Sensitivity to initial error",xlabel="Forecast lead",ylabel="Finite perturbation RMS gain",xticks=[1,5,10,15,20]);ax.legend(fontsize=8)
    fig.savefig(figures/"state-refresh.png",bbox_inches="tight");plt.close(fig)
    lock=read(OUT/"lock.json");b=pd.read_csv(OUT/"blocks.csv")
    fig,axes=plt.subplots(2,3,figsize=(13.5,6),constrained_layout=True)
    for col,task in enumerate(("short","unobserved","lttta")):
        selected=lock["selected"][task].replace(":","-");ref=lock["config"]["foundation"][task]
        for j,(role,sty) in enumerate([("test","-"),("cylinder","--")]):
            d=b[(b.role==role)&(b.task==task)].groupby(["method","block"]).mean(numeric_only=True)
            for r,metric in enumerate(["dynamic","mean"]):
                s=d.loc[selected][metric];base=d.loc[ref][metric]
                axes[r,col].plot(s.index,100*(1-s/base),sty,marker="o",ms=4,color=COLORS[j],label="Historical foil" if role=="test" else "Controlled cylinder")
                axes[r,col].axhline(0,color="0.65",lw=.7)
                axes[r,col].set_xticks(list(s.index))
                axes[r,col].set_ylabel(("Dynamic" if r==0 else "Window mean")+" MSE reduction (%)")
            axes[0,col].set_title({"short":"A · measured start","unobserved":"B · free rollout","lttta":"C · measure after issue"}[task]+"\n"+selected+" vs "+ref,fontsize=10)
            axes[1,col].set_xlabel("Issued window")
    axes[0,0].legend(fontsize=8)
    fig.savefig(figures/"physical-by-window.png",bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.7),constrained_layout=True)
    for j,k in enumerate(("J-F","J-R","J-G")):
        curves=[pd.read_csv(OUT/f"curve-{k}-{s}-520.csv") for s in (271,811,1601)]
        vals=np.stack([d.dynamic.to_numpy()*1e6 for d in curves]);x=curves[0].step.to_numpy()
        axes[0].plot(x,vals.mean(0),label=k,color=COLORS[j]);axes[0].fill_between(x,vals.min(0),vals.max(0),color=COLORS[j],alpha=.12)
    axes[0].set(title="Nine-window source validation",xlabel="Optimizer updates",ylabel="Dynamic physical MSE × 10⁶");axes[0].legend()
    d=b[(b.role=="test")&(b.task=="unobserved")].groupby(["method","block"]).mean(numeric_only=True)
    for j,name in enumerate([lock["selected"]["unobserved"].replace(":","-"),"episode_plain","simple"]):
        t=d.loc[name];axes[1].plot(t.index,100*t.pred_fluctuation/t.truth_fluctuation,label=name,color=COLORS[j],marker="o",ms=3)
    axes[1].set(title="Unobserved foil trajectories",xlabel="Issued window",ylabel="Forecast / measured fluctuation power (%)",yscale="log");axes[1].legend(fontsize=8)
    fig.savefig(figures/"closed-loop-power.png",bbox_inches="tight");plt.close(fig)


if __name__=="__main__":main()
