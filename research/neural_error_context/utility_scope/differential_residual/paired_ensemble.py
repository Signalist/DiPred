"""Pair entire trajectory files across seeds for comparison and uncertainty."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
IDS=["role","domain","rate"]

def advantage(a,b):
    return 100*(1-a/b)

def run(path):
    f=pd.read_csv(path/"files.csv.gz")
    cols=["mse","dynamic","lag1","lag4","first","early5","late5","curl_mse","div_mse"]
    cases=[]
    for ident,g in f.groupby(IDS):
        for metric in cols:
            q=g.groupby(["file","arm"])[metric].mean().unstack()
            g0=g.pivot_table(index="seed",columns="arm",values=metric)
            for key in q:
                real=q[["potential",key]].dropna() if key!="potential" else None
                if real is None or not len(real) or real[key].mean()<=0:
                    continue
                n=len(real)
                ii=np.random.default_rng(655).integers(0,n,size=(4000,n))
                a,b=real.potential.to_numpy(),real[key].to_numpy()
                low,high=np.quantile(advantage(a[ii].mean(1),b[ii].mean(1)),[.025,.975])
                per_seed=advantage(g0.potential,g0[key]).dropna()
                cases.append(dict(zip(IDS,ident),reference=key,metric=metric,files=n,seeds=len(per_seed),
                                  mean=advantage(a.mean(),b.mean()),low=low,high=high,
                                  min_seed=per_seed.min(),max_seed=per_seed.max()))
    pd.DataFrame(cases).to_csv(path/"paired_seeds.csv",index=False)
    rows=[]
    q=f.groupby(IDS+["arm"])[cols].mean().reset_index()
    for metric in cols:
        t=q.pivot(index=IDS,columns="arm",values=metric)
        for arm in t:
            valid=t[["ridge",arm]].dropna() if arm!="ridge" else t[["ridge"]]
            ratio = valid[arm] / valid.ridge
            if len(ratio):
                rows.append(dict(metric=metric,arm=arm,strata=len(valid),
                                 gain_vs_ridge=100*(1-np.exp(np.log(ratio).mean()))))
    pd.DataFrame(rows).to_csv(path/"macro_summary.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,default=HERE)
    a=p.parse_args()
    run(a.report)
