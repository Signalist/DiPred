"""Test whether a held-source amplitude explains the performance of the head-space readouts."""
import numpy as np
import pandas as pd
from .data import ROOT
from .full_residual_head_space import stage


def calibrate(d):
    d = d.copy()
    d["stage"] = d.t.map(stage)
    keys = ["seed","stage","arm"]
    oof = d[d.role=="fit"].groupby(keys+["condition","file"])[["dot","power"]].mean()
    avg = oof.groupby(keys+["condition"]).mean().groupby(keys).mean()
    factors = (avg["dot"]/avg.power.clip(lower=1e-18)).rename("alpha")
    dev = d[d.role=="dev"].join(factors,on=keys).copy()
    dev["scaled"] = 2*dev.alpha*dev["dot"]-dev.alpha**2*dev.power
    dev["scaled_reverse"] = dev.alpha*(dev.reverse_gain+dev.power)-dev.alpha**2*dev.power
    # A rotation swaps energy across origins; after averaging both origins of a file,
    # its energy equals the original energy since alpha is shared within the stage.
    dev["scaled_swapped"] = dev.alpha*(dev.swapped_gain+dev.power)-dev.alpha**2*dev.power
    rows = []
    by = ["arm","seed"]
    for lo,hi in ((1,20),(21,40),(41,60),(161,200),(21,200)):
        fields = ["mse","gain","scaled","scaled_reverse","scaled_swapped"]
        f = dev[(dev.t>=lo-1)&(dev.t<hi)].groupby(by+["condition","file"])[fields].mean()
        re = f.groupby(by+["condition"]).mean()
        macro = re.groupby(by).mean().assign(condition="equal_Re").set_index("condition",append=True)
        rows.append(pd.concat((re,macro)).reset_index().assign(lo=lo,hi=hi))
    result = pd.concat(rows,ignore_index=True)
    for k in ("gain","scaled","scaled_reverse","scaled_swapped"):
        result[k+"_pct"] = 100*result[k]/result.mse
    return factors,result


if __name__=="__main__":
    path=ROOT/"results"
    d = pd.concat([pd.read_csv(path/f"full_residual_head_space_records_{seed}.csv.gz") for seed in (42,7)])
    a,s = calibrate(d)
    a.to_csv(path/"full_residual_head_space_scales.csv")
    s.to_csv(path/"full_residual_head_space_calibrated.csv",index=False)
    print(s.query('condition=="equal_Re" and lo==21').pivot_table(index=["seed","hi"],columns="arm",
          values="scaled_pct").round(4).to_string())
