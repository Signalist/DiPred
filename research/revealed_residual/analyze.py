"""Score the entire issued stream; trajectory-paired inference at fixed seeds."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import OUT,CFG,rows,read_json

METRICS=["native","mse","direction","energy"]
PRIMARY=["Native-refresh","Simple-M0A0","Simple-M1A0","Simple-M0A1","Simple-M1A1",
         "DY-M0A0","DY-M1A0","DY-M0A1","DY-M1A1","IF-single-M1A1"]


def geometry(t):
    t=t.copy()
    t["net"]=t.native-t.mse
    t["gain"]=100*t.net/t.native
    t["cosine"]=t.direction/(2*np.sqrt(t.native*t.energy)).where(t.energy>0)
    return t


def aggregate(frame,keys):
    # Keep whole-file means before averaging files; all published role trajectories
    # have the same 42 evaluation windows, but this also handles variable lengths.
    return frame.groupby(keys,as_index=False)[METRICS].mean()


def paired(tr,scope):
    wide=tr.groupby(["file","arm"]).mse.mean().unstack()
    draws=np.random.default_rng(731).integers(len(wide),size=(5000,len(wide)))
    rows_out=[]
    for arm in wide:
        for ref in wide:
            if arm==ref:
                continue
            a,b=wide[arm].to_numpy(),wide[ref].to_numpy()
            distribution=100*(1-a[draws].mean(1)/b[draws].mean(1))
            rows_out.append(dict(scope=scope,arm=arm,ref=ref,gain=100*(1-a.mean()/b.mean()),
                            lo=np.quantile(distribution,.025),hi=np.quantile(distribution,.975),wins=sum(a<b),files=len(b)))
    return pd.DataFrame(rows_out)


def run(role):
    folder=OUT/role
    series=[];costs=[]
    for arm in sorted(d for d in folder.iterdir() if d.is_dir()):
        for p in arm.glob("*.npz"):
            seed=int(p.stem)
            archive=np.load(p)
            events=pd.read_csv(arm/(str(seed)+"-events.csv.gz"))
            costs.append(events.assign(method=arm.name))
            for row in rows(role):
                v=archive[row["file"]]
                n=len(v)
                assert v.shape==(len(row["issues"]),2,20,4) and np.isfinite(v).all()
                df=pd.DataFrame(v.reshape(-1,4),columns=METRICS)
                df["round"]=np.repeat(np.arange(1,n+1),40)
                df["channel"]=np.tile(np.repeat(["u","v"],20),n)
                df["lead"]=np.tile(np.arange(1,21),n*2)
                df["arm"]=arm.name;df["seed"]=seed;df["file"]=row["file"];df["Re"]=row["group"]
                series.append(df)
    data=pd.concat(series,ignore_index=True)
    assert set(PRIMARY).issubset(data.arm.unique())
    keys=["file","Re","arm","seed"]
    paired_tables=[];totals=[]
    for scope,sub in (("all",data),("post",data[data["round"]>1]),("cold",data[data["round"]==1]),
                      ("first10",data[data["round"]<=10]),("last10",data[data["round"]>32])):
        tr=aggregate(sub,keys)
        paired_tables.append(paired(tr,scope))
        totals.append(geometry(aggregate(tr,["arm"])).assign(scope=scope))
        if scope=="all":
            geometry(tr).to_csv(folder/"trajectory.csv",index=False)
            geometry(aggregate(tr,["arm","Re"])).to_csv(folder/"by-Re.csv",index=False)
            geometry(aggregate(tr,["arm","seed"])).to_csv(folder/"by-seed.csv",index=False)
    pd.concat(paired_tables).to_csv(folder/"paired.csv.gz",index=False)
    pd.concat(totals).to_csv(folder/"summary.csv",index=False)
    for name,extra in (("lead",["lead","channel"]),("round",["round"]),("channel",["channel"])):
        per_file=aggregate(data,keys+extra)
        result=geometry(aggregate(per_file,["arm"]+extra))
        result.to_csv(folder/(name+".csv"),index=False)
    window=aggregate(data,keys+["round"])
    geometry(window).to_csv(folder/"window.csv.gz",index=False)
    cost=pd.concat(costs)
    cost.groupby("method")[["predict_ms","reveal_ms"]].agg(["mean","median"]).to_csv(folder/"timing.csv")
    for file,x,y in (("lead","lead","mse"),("lead","lead","gain"),("round","round","gain")):
        t=pd.read_csv(folder/(file+".csv")).groupby(["arm",x])[METRICS].mean().reset_index()
        t=geometry(t)
        fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
        for a in ["Native-refresh","Simple-M1A0","Simple-M1A1","DY-M1A0","DY-M1A1","IF-single-M1A1","SimpleWide-M1A1"]:
            d=t[t.arm==a]
            ax.plot(d[x],d[y]*(1e6 if y=="mse" else 1),label=a,marker=".",lw=1.3,ls="--" if a=="IF-single-M1A1" else "-")
        ax.set(xlabel="Forecast lead" if x=="lead" else "Prediction round (first round has no feedback)",
               ylabel="Physical MSE (×10⁻⁶)" if y=="mse" else "MSE reduction vs refreshed backbone (%)")
        ax.set_xticks([1,5,10,15,20] if x=="lead" else [1,7,14,21,28,35,42])
        ax.legend(ncol=3,fontsize=8);ax.grid(alpha=.2)
        fig.savefig(folder/(file+"-"+y+".png"),dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
    means=pd.concat(totals).query('scope=="all"').set_index("arm").loc[PRIMARY[1:]]
    (means[["direction","energy","net"]]*1e6).plot.bar(ax=ax)
    ax.set(ylabel="Physical MSE components (×10⁻⁶)",xlabel="")
    ax.tick_params(axis="x",rotation=25);fig.savefig(folder/"geometry.png",dpi=160);plt.close(fig)


if __name__=="__main__":
    run(sys.argv[1])
