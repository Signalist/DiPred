"""Pair each published directional update with the calibrated rollout at the same origin."""
import re

import numpy as np
import pandas as pd

from .data import ROOT


def summarize():
    directory = ROOT/"results/matched"
    out = []
    for path in sorted(directory.glob("decoder_forecast*_dev_*.csv.gz")):
        training, horizon, seed, noise, policy = re.fullmatch(
            r"decoder_forecast(_mixed|_noise|_fork|_even)?_dev_(\d+)_s(\d+)_([^_]+)_(.+).csv.gz",path.name).groups()
        if policy == "base":
            continue
        refpath = path.with_name(f"decoder_forecast{training or ''}_dev_{horizon}_s{seed}_{noise}_base.csv.gz")
        ref, own = [pd.read_csv(p) for p in (refpath,path)]
        keys = ["condition","file","origin","t"]
        m = own.merge(ref[keys+["mse","dc"]],on=keys,suffixes=("","_base"),validate="one_to_one")
        if len(m)!=len(own) or len(m)!=len(ref) or not np.isfinite(m.mse).all():
            raise ValueError(path)
        m["closed"] = m.mse_base-m.mse
        m["mean_gain"] = m.dc_base-m.dc
        m["dynamic_gain"] = m.closed-m.mean_gain
        spans = ((1,20),(21,40),(41,80),(81,160),(161,200),(21,200),(1,200),(201,400),
                 (1,400),(401,800),(1,800),(801,960),(1,960))
        cols = ["mse_base","mse","direct","energy","closed","mean_gain","dynamic_gain"]
        for lo,hi in spans:
            if hi>int(horizon):
                continue
            f = m[(m.t>=lo-1)&(m.t<hi)].groupby(["condition","file"])[cols].mean()
            c = f.groupby("condition").mean()
            for group,a in [("equal_Re",c.mean()),*c.iterrows()]:
                files = f if group=="equal_Re" else f.xs(group,level="condition")
                out.append(dict(training=training.lstrip("_") if training else "zero",seed=int(seed),horizon=int(horizon),noise=noise,policy=policy,
                                lo=lo,hi=hi,condition=group,**a.to_dict(),
                                pct=100*a.closed/a.mse_base,direct_pct=100*a.direct/a.mse_base,
                                dynamic_pct=100*a.dynamic_gain/a.mse_base,files=len(files),
                                files_better=int((files.closed>0).sum()),files_direction=int((files.direct>0).sum())))
    df = pd.DataFrame(out)
    df.to_csv(ROOT/"results/decoder_development.csv",index=False)
    core = df[(df.condition=="equal_Re")&(df.lo==21)&(df.hi==200)]
    print(core[["training","seed","noise","policy","pct","direct_pct","dynamic_pct","files_direction"]].to_string(index=False))


if __name__=="__main__":
    summarize()
