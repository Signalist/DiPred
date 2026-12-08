"""Trajectory-weighted summaries, matched seeds and paired trajectory bootstrap."""
from functools import lru_cache
import numpy as np
import pandas as pd
from research.observable_dynamics.common import OUT as OLD
from research.observable_dynamics.score import BASE,FRAMES,WINDOWS
from .record import OUT,SEEDS


def refs(task):
    return list(dict.fromkeys(["raw","simple",BASE[task],"age-learned","spectral-plain"]))


def reference(role,task,method,seed):
    path=f"score_{role}_{task}_{method}_{42 if method=='raw' else seed}.npz"
    return OLD/path if (OLD/path).exists() else OUT/"reference"/path


def byfile(path):
    with np.load(path) as z:
        files=z["files"]; f=z["frame"].astype(np.float64).mean(3);w=z["window"]
        cost=(float(z["seconds"]),int(z["calls"]),len(files),f.shape[1])
        q=[]
        for k in range(len(files)):
            for j in range(f.shape[1]):
                for c in range(2):
                    q.append((files[k],int(z["starts"][k]),j+1,c,*f[k,j,c],*w[k,j,c]))
        d=pd.DataFrame(q,columns=["file","start","block","channel"]+FRAMES+WINDOWS)
        return d,cost


def reduce(path):
    with np.load(path) as z:
        files=z["files"];f=z["frame"][...,:2].astype(float)
        return np.array([f[files==i].mean((0,1,2,3)) for i in np.unique(files)])


@lru_cache(maxsize=32)
def resamples(size):
    return np.random.default_rng(263).integers(size,size=(10000,size))


def paired(a,b):
    a=np.asarray(a);b=np.asarray(b)
    idx=resamples(len(a))
    point=100*(1-a.mean()/b.mean())
    lo,hi=np.quantile(100*(1-a[idx].mean(1)/b[idx].mean(1)),[.025,.975])
    return point,lo,hi,int((a<b).sum())


def main():
    frames=[];costs=[]
    def add(path,role,task,name,seed):
        d,c=byfile(path);d["role"]=role;d["task"]=task;d["method"]=name;d["head_seed"]=seed
        frames.append(d)
        costs.append((role,task,name,seed,*c))
    for path in sorted((OUT/"legal").glob("*.npz")):
        role,task,name,seed,steps=path.stem.split("_")
        add(path,role,task,name+"-"+steps,int(seed))
    for role in ("calibration","test","cylinder"):
        for task in BASE:
            for ref in refs(task):
                for h,s in SEEDS.items():
                    path=reference(role,task,ref,s)
                    if path.exists() and (ref!="raw" or s==42):add(path,role,task,ref,h)
    df=pd.concat(frames)
    cols=FRAMES+WINDOWS
    keys=["role","task","method"]
    files=df.groupby(keys+["file","block","channel"])[cols].mean().reset_index()
    files["group"]=files.file.str.split("_").str[0]
    files.to_csv(OUT/"file-window.csv.gz",index=False,float_format="%.9g")
    per=files.groupby(keys+["file","group"])[cols].mean().reset_index()
    regimes=per.groupby(keys+["group"])
    regime_means=regimes[cols].mean()
    regime_means.insert(0,"n_files",regimes.file.nunique())
    regime_means.to_csv(OUT/"regimes.csv")
    per.groupby(keys)[cols].mean().to_csv(OUT/"aggregate.csv")
    files.groupby(keys+["block","channel"])[cols].mean().to_csv(OUT/"blocks.csv")
    df.groupby(keys+["head_seed","file"])[cols].mean().groupby(keys+["head_seed"]).mean().to_csv(OUT/"seeds.csv")
    pd.DataFrame(costs,columns="role task method head_seed seconds batch_calls cases windows".split()).to_csv(OUT/"inference.csv",index=False)
    rows=[]
    matched=df.groupby(keys+["file","head_seed"])[cols].mean().reset_index()
    raw=matched[matched.method=="raw"]
    matched=pd.concat([matched]+[raw.assign(head_seed=h) for h in SEEDS if h!=271])
    for (role,task),g in matched.groupby(["role","task"]):
        for metric in ("mse","dynamic","mean","dynamic_phase","pred_fluctuation"):
            w=g.pivot(index=["file","head_seed"],columns="method",values=metric)
            for name in w:
                for ref in w:
                    if name==ref:continue
                    a=w[[name,ref]].dropna().groupby(level="file").mean()
                    rows.append((role,task,metric,name,ref,len(a),*paired(a[name],a[ref])))
    pd.DataFrame(rows,columns="role task metric method reference n gain lo hi wins".split()).to_csv(OUT/"paired.csv",index=False)


if __name__=="__main__":main()
