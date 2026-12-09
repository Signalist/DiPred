"""Standalone plots derived entirely from archived physical scores and intervention traces."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import OUT,read
from .lock import REF
from research.residual_autoresearch.analysis import reference

COLORS=["#204a70","#c26535","#308376","#724f84","#626c76"]
TASK={"short":"A","unobserved":"B","lttta":"C"}


def main():
    out=OUT/"figures";out.mkdir(exist_ok=True)
    def save(fig,name,folder=out):
        fig.tight_layout();fig.savefig(folder/(name+".png"),dpi=165,bbox_inches="tight");plt.close(fig)
    p=pd.read_csv(OUT/"tables/paired.csv");lock=read(OUT/"lock.json")
    fig,axs=plt.subplots(1,3,figsize=(10.6,3.9))
    for ax,(task,method) in zip(axs,lock["selected"].items()):
        t=p[(p.task==task)&(p.method==method)&(p.reference==REF[task])]
        for i,metric in enumerate(["mse","dynamic"]):
            g=t[t.metric==metric].set_index("role").loc[["calibration","test","cylinder"]]
            y=np.arange(3)+.15*(i-.5)
            ax.hlines(y,g.lo,g.hi,color=COLORS[i]);ax.scatter(g.gain,y,color=COLORS[i],label=["full","dynamic"][i])
        ax.axvline(0,color="#888",lw=.7);ax.set_yticks(range(3),["source","foil","cylinder"])
        ax.set_xlabel("MSE improvement (%)");ax.set_title(TASK[task]+"   "+method,fontsize=10);ax.invert_yaxis()
    axs[0].legend(loc="best",fontsize=8);save(fig,"locked")
    fig,axs=plt.subplots(1,3,figsize=(11,3.3),sharey=True);records=[]
    for ax,path in zip(axs,sorted((OUT/"oracle").glob("single-*.csv.gz"))):
        raw=pd.read_csv(path);kind=path.name[len("single-"):-len(".csv.gz")]
        g=raw.groupby(["strength","refresh","lead","file"],as_index=False).mse.mean().groupby(["strength","refresh","lead"]).mse.mean()
        for strength in ["component","matched"]:
            s=g.loc[strength].unstack(0)
            for name in ["phase","amplitude","both","random"]:
                v=100*(1-s[name]/s.legal)
                records.extend([(kind,strength,name,int(j),float(q)) for j,q in v.items()])
                if strength=="matched":ax.plot(v.index,v,label=name,color=COLORS[["phase","amplitude","both","random"].index(name)],lw=1.7)
        ax.set_title(kind);ax.set_xlabel("Lead");ax.axhline(0,color="#888",lw=.6);ax.set_xticks([5,10,15,20])
    axs[0].set_ylabel("MSE improvement over legal (%)");axs[-1].legend(fontsize=8)
    pd.DataFrame(records,columns=["model","strength","refresh","lead","mse_gain"]).to_csv(OUT/"oracle/decay.csv",index=False)
    save(fig,"single-refresh",OUT/"oracle")
    legal=[]
    paths=[(p.stem.split("_")[2],p) for p in (OUT/"legal").glob("calibration_short_*_normal.npz")]
    paths.extend([("spectral-plain-"+str(s),reference("calibration","short","spectral-plain",s)) for s in (42,7,109)])
    for label,path in paths:
        with np.load(path) as data:
            f=data["frame"][:,0,:,:,0].mean(1);ids=data["files"]
            per=np.mean([f[ids==k].mean(0) for k in np.unique(ids)],axis=0)
            legal.extend([(label,i+1,float(v)) for i,v in enumerate(per)])
    for path in (OUT/"oracle").glob("single-*.csv.gz"):
        data=pd.read_csv(path);g=data[(data.refresh=="legal")&(data.strength=="component")]
        per=g.groupby(["file","lead"]).mse.mean().groupby("lead").mean()
        legal.extend([(path.name.split(".")[0],i,float(v)) for i,v in per.items()])
    pd.DataFrame(legal,columns=["source_method","lead","mse"]).to_csv(OUT/"oracle/comparable-legal-leads.csv",index=False)
    fig,axs=plt.subplots(1,2,figsize=(8.2,3.3));response=[]
    for j,k in enumerate(["REF","RESET","CARRY","OPEN","DAMP"]):
        name="REF" if k=="REF" else "unobserved-"+k+"-337-w32"
        f=OUT/f"response-validation-{name}-337.csv"
        if not f.exists():continue
        g=pd.read_csv(f);response.append(g.assign(method=k))
        for ax,d in zip(axs,["temporal","white"]):
            v=g[(g.direction==d)&(g.eps==.0002)].groupby("block").physical_gain
            ax.plot(v.median().index,v.median(),label=k,color=COLORS[j])
            ax.set_title(d);ax.set_xlabel("Forecast window");ax.set_yscale("log")
    axs[0].set_ylabel("Median physical RMS gain");axs[-1].legend(fontsize=7,ncol=2)
    if response:
        r=pd.concat(response);q=r.groupby(["method","direction","eps","block"]).physical_gain.agg(["median","min","max"])
        q.to_csv(OUT/"response-summary.csv");save(fig,"perturbations")
    else:plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8.2,3.3))
    control=pd.read_csv(OUT/"controls/waves.csv")
    for k,g in control.groupby("kind"):
        axs[0].plot(g.steps,g.window3,label=k,marker="o",ms=3)
    axs[0].set_yscale("log");axs[0].set(xlabel="Optimizer updates",ylabel="Relative MSE at window 3",title="Manufactured wave");axs[0].legend(fontsize=8)
    for k in ["FULL","POOL"]:
        curves=[pd.read_csv(f) for f in (OUT).glob(f"curve-direct-{k}-*-w32.csv")]
        g=pd.concat(curves).groupby("step").relative
        axs[1].plot(g.mean().index,100*(1-g.mean()),label=k,marker="o",ms=3)
    axs[1].set(xlabel="Optimizer updates",ylabel="Validation dynamic improvement (%)",title="PDE direct fit, A/C");axs[1].axhline(0,color="#888",lw=.6);axs[1].legend(fontsize=8)
    save(fig,"controls-and-training")
if __name__=="__main__":main()
