"""Aggregate physical metrics within files before comparing methods or resampling."""
import numpy as np
import pandas as pd
from .common import OUT
from .score import BASE,FRAMES,WINDOWS


def interval(a,b):
    """Percent MSE reduction relative to b, paired trajectory bootstrap."""
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    ix=np.random.default_rng(20261208).integers(len(a),size=(10000,len(a)))
    gain=100*(1-a.mean()/b.mean())
    lo,hi=np.quantile(100*(1-a[ix].mean(1)/b[ix].mean(1)),[.025,.975])
    return gain,lo,hi


def main():
    frames=[];cost=[]
    for p in sorted(OUT.glob("score_*.npz")):
        role,task,tail=p.stem[6:].split("_",2)
        name,seed=tail.rsplit("_",1)
        with np.load(p) as z:
            f=z["frame"].astype(np.float64).mean(3)
            w=z["window"]
            n,blocks,c,_=f.shape
            ii,jj,cc=np.indices((n,blocks,c)).reshape(3,-1)
            row=pd.DataFrame(dict(role=role,task=task,method=name,seed=int(seed),
                file=z["files"][ii],start=z["starts"][ii],block=jj+1,channel=cc))
            for k,v in enumerate(FRAMES): row[v]=f[...,k].ravel()
            for k,v in enumerate(WINDOWS): row[v]=w[...,k].ravel()
            frames.append(row)
            cost.append(dict(role=role,task=task,method=name,seed=seed,seconds=float(z["seconds"]),
                             batched_native_calls=int(z["calls"]),cached=bool(z["cached_native"]),samples=n,windows=blocks))
    df=pd.concat(frames,ignore_index=True)
    df["group"]=df.file.str.replace(".h5","",regex=False).str.split("_").str[0]
    keys=["role","task","method"]
    cols=FRAMES+WINDOWS
    # Store per-file, per-window, velocity-channel moments; NPZ retains all origins and leads.
    file=df.groupby(keys+["file","group","block","channel"])[cols].mean().reset_index()
    file.to_csv(OUT/"file-window.csv.gz",index=False,float_format="%.9g")
    perfile=file.groupby(keys+["file","group"])[cols].mean().reset_index()
    perfile.groupby(keys+["group"])[cols].mean().reset_index().to_csv(OUT/"regimes.csv",index=False)
    file.groupby(keys+["channel","block"])[cols].mean().reset_index().to_csv(OUT/"blocks.csv",index=False)
    perfile.groupby(keys)[cols].mean().reset_index().to_csv(OUT/"aggregate.csv",index=False)
    byseed=df.groupby(keys+["seed","file"]).mse.mean().groupby(keys+["seed"]).mean()
    byseed.to_csv(OUT/"seed-mse.csv")
    rows=[]
    for (role,task),d in perfile.groupby(["role","task"]):
        wide=d.pivot(index="file",columns="method",values="mse")
        refs={"raw","simple",BASE[task],"spectral-teacher","spectral-plain","diffusion-control","transport-teacher","ordinary-mixed","age-cosine","age-teacher"}
        for name in wide:
            for ref in sorted(refs.intersection(wide.columns)):
                if ref==name: continue
                v=wide[[name,ref]].dropna()
                gain,lo,hi=interval(v[name],v[ref])
                rows.append((role,task,name,ref,len(v),int((v[name]<v[ref]).sum()),gain,lo,hi))
    pd.DataFrame(rows,columns="role task method reference n wins gain lo hi".split()).to_csv(OUT/"paired.csv",index=False)
    pd.DataFrame(cost).to_csv(OUT/"cost-by-panel.csv",index=False)


if __name__=="__main__": main()
