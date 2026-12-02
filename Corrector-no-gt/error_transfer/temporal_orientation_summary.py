"""Pair each time-orientation intervention with the strong and within-window controls."""
import re

import numpy as np
import pandas as pd

from .data import ROOT


def summarize():
    directory=ROOT/"results/matched"
    out=[]
    for path in sorted(directory.glob("temporal_orientation_dev_*.csv.gz")):
        h,seed,noise,arm=re.fullmatch(r"temporal_orientation_dev_(\d+)_s(\d+)_([^_]+)_(.+)\.csv\.gz",path.name).groups()
        if arm=="base":
            continue
        prefix=f"temporal_orientation_dev_{h}_s{seed}_{noise}"
        own=pd.read_csv(path)
        keys=["condition","file","origin","t"]
        base=pd.read_csv(directory/f"{prefix}_base.csv.gz")[keys+["mse","dc"]]
        paired=own.merge(base,on=keys,suffixes=("","_base"),validate="one_to_one")
        if len(paired)!=len(base) or len(paired)!=len(own) or not np.isfinite(paired.mse).all():
            raise ValueError(path)
        paired["closed"]=paired.mse_base-paired.mse
        paired["dynamic"]=paired.closed-(paired.dc_base-paired.dc)
        for name in ("current","initial","unordered"):
            ref=directory/f"{prefix}_{name}.csv.gz"
            if ref.is_file():
                q=pd.read_csv(ref)[keys+["mse"]].rename(columns={"mse":"ref"})
                paired=paired.merge(q,on=keys,validate="one_to_one")
                paired[name]=paired.ref-paired.mse
                paired=paired.drop(columns="ref")
            else:
                paired[name]=float("nan")
        cols=["mse_base","closed","dynamic","direct","energy","current","initial","unordered"]
        for lo,hi in ((1,20),(21,40),(41,80),(81,160),(161,200),(21,200),(1,200),(201,400),
                      (1,400),(401,800),(1,800),(801,960),(1,960)):
            if hi>int(h):
                continue
            g=paired[(paired.t>=lo-1)&(paired.t<hi)].groupby(["condition","file"])[cols].mean()
            regimes=g.groupby("condition").mean()
            for condition,v in [("equal_Re",regimes.mean()),*regimes.iterrows()]:
                f=g if condition=="equal_Re" else g.xs(condition)
                out.append(dict(seed=int(seed),noise=noise,h=int(h),arm=arm,lo=lo,hi=hi,condition=condition,
                                pct=100*v.closed/v.mse_base,direct_pct=100*v.direct/v.mse_base,
                                dynamic_pct=100*v.dynamic/v.mse_base,vs_current_pct=100*v.current/v.mse_base,
                                vs_initial_pct=100*v.initial/v.mse_base,vs_unordered_pct=100*v.unordered/v.mse_base,
                                files=len(f),better=int((f.closed>0).sum()),**v.to_dict()))
    df=pd.DataFrame(out)
    df.to_csv(ROOT/"results/temporal_orientation_development.csv",index=False)
    print(df[(df.condition=="equal_Re")&(df.lo==21)&(df.hi==200)][
        ["seed","noise","arm","pct","direct_pct","vs_current_pct","vs_initial_pct","vs_unordered_pct"]
    ].to_string(index=False))


if __name__=="__main__":
    summarize()
