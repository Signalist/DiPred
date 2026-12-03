"""Equal-trajectory statistics and paired original-trajectory bootstrap."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import OUT
from .metrics import rows

METRICS=["native","mse","Q","A"]


def summarize(frame):
    v=frame[METRICS].astype(float).mean()
    d=frame.native-frame.mse
    a=frame[METRICS].astype(float).to_numpy()
    rng=np.random.default_rng(714803)
    boot=a[rng.integers(len(a),size=(5000,len(a)))].mean(1)
    lo,hi=np.quantile(100*(1-boot[:,1]/boot[:,0]),[.025,.975])
    return pd.Series(dict(**v.to_dict(),gain=100*(1-v.mse/v.native),lo=lo,hi=hi,
        delta=v.Q-v.A,improved=(d>0).sum(),negative_alignment=(frame.A<0).sum(),
        cosine=v.A/(2*np.sqrt(v.native*v.Q)),tracks=len(a),
        largest_share=d.abs().max()/max(d.abs().sum(),1e-30),
        minimum_loo_gain=np.min(100*(1-(a[:,1].sum()-a[:,1])/(a[:,0].sum()-a[:,0])))))


def main():
    x=pd.concat([pd.read_csv(OUT/p) for p in ("direct-windows.csv.gz","full-track.csv.gz")],ignore_index=True)
    keys=["role","method"]
    assert (x.mse-x.native-x.Q+x.A).abs().max()<5e-9
    for label,cols in [("trajectory",["file","group","re","aoa"]),("lead",["lead"]),("channel",["channel"]),
                       ("lead-channel",["lead","channel"]),("group",["group"]),("re",["re"]),("angle",["aoa"])]:
        per=x.groupby(keys+["seed","file"]+[c for c in cols if c!="file"],as_index=False)[METRICS].mean()
        per=per.groupby(keys+cols)[METRICS].mean()
        per["gain"]=100*(1-per.mse/per.native)
        per["delta"]=per.Q-per.A
        per.to_csv(OUT/f"by-{label}.csv")
    file=x.groupby(keys+["file"])[METRICS].mean().reset_index()
    score=file.groupby(keys).apply(summarize)
    score.to_csv(OUT/"scores.csv")
    per=x.groupby(keys+["seed","file"])[METRICS].mean().reset_index()
    per.groupby(keys+["seed"]).apply(summarize).to_csv(OUT/"seed-scores.csv")
    sensitivity=[]
    for (role,method),panel in x[x.role.isin(["confirmation","full_track"])].groupby(keys):
        f=panel.groupby(["group","file"])[METRICS].mean().reset_index()
        for g in sorted(f.group.unique()):
            v=f[f.group!=g][METRICS].mean()
            sensitivity.append(dict(role=role,method=method,excluded_group=g,
                gain=100*(1-v.mse/v.native),files=(f.group!=g).sum()))
    pd.DataFrame(sensitivity).to_csv(OUT/"leave-group-out.csv",index=False)
    leads=pd.read_csv(OUT/"by-lead.csv")
    for role in ("confirmation","full_track","development"):
        f,axes=plt.subplots(2,1,figsize=(8.2,7),sharex=True,constrained_layout=True)
        panel=leads[leads.role==role]
        base=panel[panel.method=="C0"]
        axes[0].plot(base.lead,base.native*1e6,label="Frozen DiPred",c="black",ls="--")
        for method,label in [("C0","Published C0"),("selected","Early-stop C0 (physical loss)"),
                             ("extended","Extended 3D CNN"),("rollout_C0","Rollout-trained C0"),("decoder_stage","3D CNN + decoder contrast")]:
            m=panel[panel.method==method]
            if len(m):
                axes[0].plot(m.lead,m.mse*1e6,label=label,marker=".",lw=1.5)
                axes[1].plot(m.lead,m.gain,label=label,marker=".",lw=1.5)
        axes[0].set_ylabel("Physical MSE × 10⁶")
        axes[1].set_ylabel("MSE reduction vs frozen DiPred (%)")
        axes[1].set_xlabel("Forecast frame")
        axes[1].set_xticks(range(1,21))
        axes[1].axhline(0,color="black",ls="--",lw=1)
        for ax in axes:
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=9)
        f.savefig(OUT/f"{role}-20-frames.png",dpi=155)
        plt.close(f)
    print(score.loc["confirmation"].to_string(),flush=True)


if __name__=="__main__":
    main()
