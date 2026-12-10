"""Compute source-level comparisons with a paired trajectory bootstrap."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
COMPARE=("native","simple_refit","strong_direct","linear","empirical","fforma6","ordinary_ridge","ordinary_logit",
         "fixed_H","prior_final","erm","paired","window","shuffled","agreement","history")

def bootstrap(pairs,arm,ref,replicates=4000):
    """Resample complete source trajectories jointly across both sampling rates."""
    strata=[]
    support=0
    rng=np.random.default_rng(358)
    for _,part in pairs.groupby(level=["role","domain"]):
        v=part.unstack("rate")
        good=v[[arm,ref]].notna().all(axis=1)
        d=v.loc[good,[arm,ref]]
        if not len(d):
            continue
        support+=len(d)
        a,b=d[arm].to_numpy(),d[ref].to_numpy()
        ix=rng.integers(len(a),size=(replicates,len(a)))
        estimate=np.log(a.mean(0)/b.mean(0))
        sampled=np.log(a[ix].mean(1)/b[ix].mean(1))
        strata.append((estimate,sampled))
    actual=np.concatenate([s[0] for s in strata]).mean()
    samples=np.concatenate([s[1] for s in strata],axis=1).mean(1)
    return (100*(1-np.exp(actual)),*np.quantile(100*(1-np.exp(samples)),[.025,.975]),support,
            sum(len(s[0]) for s in strata))

def run(path):
    f=pd.read_csv(path/"files.csv.gz")
    index=["role","domain","file","rate","arm"]
    outcomes=["mse","first","early5","late5","dynamic","mean_field","lag1","lag4"]
    records=[]
    for scope,part in (("all",f),("paired_numeric",f[f.role=="sim_validation"]),
                       ("unpaired_source",f[f.role!="sim_validation"])):
        for measure in outcomes:
            g=part.groupby(index)[measure].mean().unstack("arm")
            for a in ("erm","paired","agreement","history"):
                for ref in COMPARE:
                    if ref==a or a not in g or ref not in g:
                        continue
                    groups=g[[a,ref]].dropna()
                    if not len(groups):
                        continue
                    d=bootstrap(groups,a,ref)
                    records.append(dict(scope=scope,metric=measure,model=a,reference=ref,
                                        improvement=d[0],lower=d[1],upper=d[2],files=d[3],strata=d[4]))
    pd.DataFrame(records).to_csv(path/"macro_bootstrap.csv",index=False)
    raw=pd.read_csv(path/"window_risks.csv.gz")
    records=[]
    for key,p in raw.groupby(["domain","seed","rate","native_useful"]):
        r=dict(zip(("domain","seed","rate","prior_final_win"),key),windows=len(p),files=p.file.nunique())
        for a in COMPARE:
            if a not in p:
                continue
            f=p.groupby("file")[[a,"fixed_H"]].mean()
            if a=="fixed_H":
                r[a]=0
            else:
                r[a]=100*(1-f[a].mean()/f.fixed_H.mean())
        records.append(r)
    pd.DataFrame(records).to_csv(path/"conditional_improvement.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=HERE)
    run(p.parse_args().output)
