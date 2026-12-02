"""Pair each innovation-law rollout with the exact corresponding strong history policy."""
import re

import numpy as np
import pandas as pd

from .data import ROOT


def summarize():
    result=[]
    directory=ROOT/"results/matched"
    for path in sorted(directory.glob("increment_reconciliation_*_base.csv.gz")):
        role,h,seed,noise=re.fullmatch(r"increment_reconciliation_(source|dev)_(\d+)_s(\d+)_([^_]+)_base\.csv\.gz",path.name).groups()
        prefix=path.name[:-len("base.csv.gz")]
        keys=["condition","file","origin","t"]
        base=pd.read_csv(path)[keys+["mse","dc"]].rename(columns={"mse":"base","dc":"base_dc"})
        for own in sorted(directory.glob(prefix+"*.csv.gz")):
            arm=own.name[len(prefix):-len(".csv.gz")]
            if arm=="base":
                continue
            x=pd.read_csv(own).merge(base,on=keys,validate="one_to_one")
            if len(x)!=len(base) or not np.isfinite(x.mse).all():
                raise ValueError(own)
            x["closed"]=x.base-x.mse
            x["dynamic"]=x.closed-(x.base_dc-x.dc)
            for name in ("reset","white","unordered","within","clear","first"):
                control=directory/(prefix+name+".csv.gz")
                if control.is_file():
                    ref=pd.read_csv(control)[keys+["mse"]].rename(columns={"mse":name})
                    x=x.merge(ref,on=keys,validate="one_to_one")
                    x[name]-=x.mse
                else:
                    x[name]=np.nan
            cols=["base","closed","dynamic","direct","energy","memory_direct","memory_energy",
                  "reset","white","unordered","within","clear","first"]
            for lo,hi in ((1,20),(21,40),(41,80),(81,160),(161,200),(21,200),(41,200),(1,200),
                          (201,400),(1,400),(401,800),(1,800),(801,960),(1,960)):
                if hi>int(h):
                    continue
                f=x[(x.t>=lo-1)&(x.t<hi)].groupby(["condition","file"])[cols].mean()
                g=f.groupby("condition").mean()
                for re,v in [("equal_Re",g.mean()),*g.iterrows()]:
                    file_scores=f if re=="equal_Re" else f.xs(re)
                    result.append(dict(role=role,seed=int(seed),noise=noise,h=int(h),arm=arm,lo=lo,hi=hi,
                                       condition=re,files=len(file_scores),better=int((file_scores.closed>0).sum()),
                                       **{c+"_pct":100*v[c]/v.base for c in cols if c not in ("base","energy","memory_energy")},
                                       **v.to_dict()))
    full=pd.DataFrame(result)
    full.to_csv(ROOT/"results/increment_reconciliation_summary.csv",index=False)
    print(full[(full.condition=="equal_Re")&(full.lo==21)&(full.hi==200)][
        ["role","seed","noise","arm","closed_pct","direct_pct","memory_direct_pct","reset_pct","within_pct"]
    ].to_string(index=False))


if __name__=="__main__":
    summarize()
