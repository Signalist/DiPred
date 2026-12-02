"""Measure the independent direction after accounting for visible issued waves. All gains use measured errors."""
import numpy as np
import pandas as pd
import torch

from .data import ROOT
from .full_residual_smoother import VIEWS


def matrix(rows,n):
    g=np.empty((len(rows),n,n))
    for i in range(n):
        for j in range(i,n):
            g[:,i,j]=g[:,j,i]=rows[f"g{i}{j}"].values
    return g


def calibrated(moment):
    # Remove the part of the new suggestion spanned by the pre-existing directions, on source data alone.
    g=moment[:-2,:-2]
    scale=g.diagonal().clip(min=1e-24)**.5
    inv=np.linalg.pinv(g/scale[:,None]/scale[None,:],rcond=1e-7)/scale[:,None]/scale[None,:]
    base=inv@moment[:-2,-1]
    beta=inv@moment[:-2,-2]
    residual=np.r_[-beta,1.]
    power=residual@moment[:-1,:-1]@residual
    dot=residual@(moment[:-1,-1]-moment[:-1,:-2]@base)
    alpha=dot/max(power+.02*moment[-2,-2],1e-24)
    return np.r_[base,0.], np.r_[base,0.]+alpha*residual


def summarize(rows):
    weights={}
    results=[]
    keys=["arm","level","seed","stage"]
    for (arm,level,seed,stage),part in rows.groupby(keys):
        n=5 if level=="child" else 3
        train=part[part.role=="new_start"]
        freq=train.groupby(["condition","file"]).file.transform("size")*train.groupby("condition").file.transform("nunique")
        base,combo=calibrated(np.average(matrix(train,n),axis=0,weights=1/freq))
        weights[arm,level,seed,stage]=combo
        weights["base_"+arm,level,seed,stage]=base
        g=matrix(part,n)
        def score(w):
            return 2*(g[:,:-1,-1]@w)-np.einsum("i,nij,j->n",w,g[:,:-1,:-1],w)
        p=part[["condition","file","origin","origin_seed","role","window","arm","level","seed","mse","gain"]].copy()
        p["base_gain"]=score(base)
        p["combined_gain"]=score(combo)
        p["independent"]=p.combined_gain-p.base_gain
        p["cos_dot"]=g[:,-2,-1]
        p["cos_pred"]=g[:,-2,-2]
        p["cos_true"]=g[:,-1,-1]
        p["pred_rms_ratio"]=np.sqrt(g[:,-2,-2]/np.maximum(g[:,-1,-1],1e-30))
        results.append(p)
    out=pd.concat(results,ignore_index=True)
    out.to_csv(ROOT/"results/full_residual_smoother_calibrated.csv.gz",index=False)
    torch.save(weights,ROOT/"weights/full_residual_smoother_calibration.pt")
    keys=["role","arm","level","seed"]
    vals=["mse","gain","base_gain","combined_gain","independent","cos_dot","cos_true","cos_pred"]
    sums=[]
    for name,mask in (("21-200",out.window>=2),("W2",out.window==2),("W5",out.window==5),("161-200",out.window>=9)):
        part=out[mask]
        by=part.groupby(keys+["condition","file"])[vals].mean().groupby(keys+["condition"]).mean()
        eq=by.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
        tab=pd.concat([by,eq]).reset_index()
        for v in ("gain","base_gain","combined_gain","independent"):
            tab[v+"_pct"]=100*tab[v]/tab.mse
        tab["cosine"]=tab.cos_dot/(tab.cos_true*tab.cos_pred).clip(lower=1e-32).pow(.5)
        sums.append(tab.assign(period=name))
    return pd.concat(sums,ignore_index=True)


if __name__=="__main__":
    src=[pd.read_csv(ROOT/"results"/f"full_residual_smoother_{v}_{s}_records.csv.gz") for s in (42,7) for v in VIEWS]
    s=summarize(pd.concat(src,ignore_index=True))
    s.to_csv(ROOT/"results/full_residual_smoother_summary.csv",index=False)
    for level in ("parent","child"):
        print(level,s.query('level==@level and period=="21-200" and role=="held" and condition=="equal_Re"')[
            ["arm","seed","gain_pct","base_gain_pct","independent_pct","cosine"]].round(3).to_string(index=False))
