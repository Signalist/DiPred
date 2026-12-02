"""Per-file, paired accounting for direct measurement-supervised sign propagation."""
import re

import numpy as np
import pandas as pd

from .data import ROOT


def summarize():
    directory=ROOT/"results/matched"
    out=[]
    for path in sorted(directory.glob("residual_*sign_dev_*.csv.gz")):
        variant,h,seed,noise,arm=re.fullmatch(r"residual_(weighted_)?sign_dev_(\d+)_s(\d+)_([^_]+)_(.+)\.csv.gz",path.name).groups()
        if arm=="base":
            continue
        ref=pd.read_csv(directory/f"residual_{variant or ''}sign_dev_{h}_s{seed}_{noise}_base.csv.gz")
        own=pd.read_csv(path)
        key=["condition","file","origin","t"]
        m=own.merge(ref[key+["mse","dc"]],on=key,suffixes=("","_base"),validate="one_to_one")
        if len(m)!=len(own) or len(m)!=len(ref) or not np.isfinite(m.mse).all():
            raise ValueError(path)
        m["closed"]=m.mse_base-m.mse
        m["dynamic"]=m.closed-(m.dc_base-m.dc)
        cols=["mse_base","closed","dynamic","direct","energy","sign_accuracy","high_conf_accuracy","low_conf_accuracy","brier"]
        for lo,hi in ((1,20),(21,40),(41,80),(81,160),(161,200),(21,200),(1,200),
                      (201,400),(1,400),(401,800),(1,800),(801,960),(1,960)):
            if hi>int(h):
                continue
            f=m[(m.t>=lo-1)&(m.t<hi)].groupby(["condition","file"])[cols].mean()
            groups=f.groupby("condition").mean()
            for group,a in [("equal_Re",groups.mean()),*groups.iterrows()]:
                files=f if group=="equal_Re" else f.xs(group)
                out.append(dict(objective="weighted" if variant else "sign",h=int(h),seed=int(seed),noise=noise,arm=arm,lo=lo,hi=hi,condition=group,
                                pct=100*a.closed/a.mse_base,direct_pct=100*a.direct/a.mse_base,
                                dynamic_pct=100*a.dynamic/a.mse_base,files=len(files),better=int((files.closed>0).sum()),
                                **a.to_dict()))
    tab=pd.DataFrame(out)
    tab.to_csv(ROOT/"results/residual_sign_development.csv",index=False)
    print(tab[(tab.condition=="equal_Re")&(tab.lo==21)&(tab.hi==200)][
        ["objective","seed","noise","arm","pct","direct_pct","sign_accuracy","brier"]].to_string(index=False))


if __name__=="__main__":
    summarize()
