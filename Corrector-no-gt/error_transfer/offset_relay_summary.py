"""Aggregate matched signed-parent transport experiments after scoring each own rollout."""
import re

import numpy as np
import pandas as pd

from .data import ROOT


def summarize():
    dest=ROOT/"results/matched"
    out=[]
    for path in sorted(dest.glob("offset_relay_dev_*.csv.gz")):
        m=re.fullmatch(r"offset_relay_dev_(\d+)_s(\d+)_([^_]+)_(.+)\.csv\.gz",path.name)
        h,seed,noise,arm=m.groups()
        if arm=="base":
            continue
        ref=pd.read_csv(dest/f"offset_relay_dev_{h}_s{seed}_{noise}_base.csv.gz")
        own=pd.read_csv(path)
        key=["file","condition","origin","t"]
        s=own.merge(ref[key+["mse","dc"]],on=key,suffixes=("","_base"),validate="one_to_one")
        if len(s)!=len(own) or len(s)!=len(ref) or not np.isfinite(s.mse).all():
            raise ValueError(path)
        s["gain"]=s.mse_base-s.mse
        s["dynamic"]=s.gain-(s.dc_base-s.dc)
        for a,b in ((1,20),(21,40),(41,80),(81,160),(161,200),(21,200),(1,200),(201,400),
                    (1,400),(401,800),(1,800),(801,960),(1,960)):
            if b>int(h):
                continue
            byfile=s[(s.t>=a-1)&(s.t<b)].groupby(["condition","file"])[["mse_base","gain","dynamic","direct","energy"]].mean()
            groups=byfile.groupby("condition").mean()
            for re_value,v in [("equal_Re",groups.mean()),*groups.iterrows()]:
                f=byfile if re_value=="equal_Re" else byfile.xs(re_value)
                out.append(dict(seed=seed,noise=noise,h=int(h),arm=arm,lo=a,hi=b,condition=re_value,
                                pct=100*v.gain/v.mse_base,direct_pct=100*v.direct/v.mse_base,
                                dynamic_pct=100*v.dynamic/v.mse_base,files=len(f),better=int((f.gain>0).sum()),
                                **v.to_dict()))
    df=pd.DataFrame(out)
    df.to_csv(ROOT/"results/offset_relay_development.csv",index=False)
    print(df[(df.condition=="equal_Re")&(df.lo==21)&(df.hi==200)][["seed","noise","arm","pct","direct_pct","dynamic_pct"]].to_string(index=False))


if __name__=="__main__":
    summarize()
