import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .common import OUT


def paired(g):
    a=g[["base","mse","A","Q"]].to_numpy()
    e,m,d,q=a.mean(0)
    samples=a[np.random.default_rng(96231).integers(len(a),size=(5000,len(a)))].mean(1)
    low,high=np.quantile(100*(1-samples[:,1]/samples[:,0]),[.025,.975])
    diff=a[:,0]-a[:,1]
    return pd.Series(dict(base=e,mse=m,A=d,Q=q,net=d-q,gain=100*(1-m/e),lo=low,hi=high,
        wins=(diff>1e-11).sum(),losses=(diff < -1e-11).sum(),n=len(g),
        largest_share=np.abs(diff).max()/max(np.abs(diff).sum(),1e-18)))


def main():
    d=pd.read_csv(OUT/"window-errors.csv.gz")
    keys=["role","method"]
    metrics=["base","mse","A","Q","common_A","common_Q","fluct_A","fluct_Q",
             "base_increment","increment","truth_power","forecast_power"]
    metrics+=[c for c in d if c.startswith("region")]
    files=d.groupby(keys+["seed","file","group","re","aoa"],as_index=False)[metrics].mean()
    files.to_csv(OUT/"trajectory-errors.csv.gz",index=False)
    mean=files.groupby(keys+["file","group","re","aoa"],as_index=False)[metrics].mean()
    summary=mean.groupby(keys).apply(paired)
    summary.to_csv(OUT/"scores.csv")
    files.groupby(keys+["seed"]).apply(paired).to_csv(OUT/"seed-scores.csv")
    for g in ("group","aoa","re"):
        mean.groupby(keys+[g])[metrics].mean().to_csv(OUT/f"by-{g}.csv")
    lgo=[]
    for (role,method),part in mean[mean.role.isin(["full_track","confirmation"])].groupby(keys):
        for group in sorted(part.group.unique()):
            keep=part[part.group!=group]
            lgo.append(dict(role=role,method=method,excluded=group,gain=100*(1-keep.mse.mean()/keep.base.mean())))
    pd.DataFrame(lgo).to_csv(OUT/"leave-group-out.csv",index=False)
    name=json.loads((OUT/"lock.json").read_text())["family"]
    # Additional eligible comparisons versus the separately trained strong readout.
    pairs=[]
    for role,part in mean.groupby("role"):
        for ref,m in [("direct",name),("direct_last",name+"_last"),
                      (name+"_last_replaced",name+"_last")]:
            a,b=[part[part.method==k].set_index("file") for k in (ref,m)]
            v=b.copy()
            v["base"]=a.mse
            v["A"],v["Q"]=0.,0. # only the paired MSE difference is interpreted here
            stat=paired(v)
            pairs.append(dict(role=role,method=m,reference=ref,gain=stat.gain,lo=stat.lo,hi=stat.hi))
    pd.DataFrame(pairs).to_csv(OUT/"paired-methods.csv",index=False)
    lead=pd.read_csv(OUT/"lead-errors.csv.gz").groupby(["role","method","lead"],as_index=False)[["base","mse","A","Q"]].mean()
    fig,axes=plt.subplots(2,2,figsize=(11,6.5),sharex=True,constrained_layout=True)
    for col,role in enumerate(("confirmation","full_track")):
        axes[0,col].set_title("Registered origins" if col==0 else "Full-track coverage")
        for method in ("Backbone","SimpleRes","direct",name,name+"_last"):
            s=lead[(lead.role==role)&(lead.method==method)]
            axes[0,col].plot(s.lead,s.mse*1e6,label=method)
            axes[1,col].plot(s.lead,100*(1-s.mse/s.base),label=method)
        axes[1,col].axhline(0,color="black",lw=.5)
        axes[1,col].set_xlabel("Physical forecast lead")
        axes[1,col].set_xticks([1,5,10,15,20])
    axes[0,0].set_ylabel("Physical MSE × 10⁶")
    axes[1,0].set_ylabel("MSE reduction vs SimpleRes (%)")
    axes[0,0].legend(fontsize=8)
    fig.savefig(OUT/"lead-curves.png",dpi=160)
    print(summary.loc["confirmation"].round(6).to_string())


if __name__=="__main__":
    main()
