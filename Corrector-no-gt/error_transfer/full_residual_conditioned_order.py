"""Can a prefix-inferred flow condition change which signed increments reduce strong error?"""
import json

import numpy as np
import pandas as pd
import torch.nn.functional as F
from flow import records
from .data import ROOT
from .full_residual_ordered_bands import BANDS, collect, feature_ids, grams, summarize
from wake_audit.evaluate import configure


def prefix_signature(prefix):
    # Same 8x16 velocity sequence and normalized 4x8 summaries as the source angle probe.
    n,c,t,h,w = prefix.shape
    x = F.avg_pool2d(prefix.flatten(1,2),4).reshape(n,c,t,h//4,w//4).double()
    speed = x.square().sum(1).mean((1,2,3)).sqrt().clamp_min(1e-12)
    mean, amplitude = x.mean(2), x.std(2,unbiased=False)
    moments = F.avg_pool2d(mean,2), F.avg_pool2d(amplitude,2)
    return np.concatenate([m.flatten(1).cpu().numpy() for m in moments],axis=1)/speed.cpu().numpy()[:,None]


def predict_angle(signatures, angles, fit):
    center = signatures[fit].mean(0)
    spread = signatures[fit].std(0).clip(.01)
    z = (signatures-center)/spread
    y = angles[fit]
    matrix = z[fit].T@z[fit]
    weights = np.linalg.solve(matrix+.1*len(y)*np.eye(len(matrix)),z[fit].T@(y-y.mean()))
    return y.mean()+z@weights


def rotated_conditions(block, estimated, seed):
    # Permute whole files within Re while retaining each file's four origin ranks.
    # Distinct per-Re cyclic offsets prevent a single common relabeling across all Re.
    out = estimated.copy()
    rng = np.random.default_rng(seed)
    for _,group in block.groupby("condition",sort=True):
        groups = [g.sort_values("origin").index.to_numpy() for _,g in group.groupby("file",sort=True)]
        offset = int(rng.integers(1,len(groups)))
        for i,ids in enumerate(groups):
            out[ids] = estimated[groups[(i+offset)%len(groups)]]
    return out


def score_band(matrices,ids,fit,test,proportion,state=None):
    data = matrices[:,ids][:,:,ids]
    cross = matrices[:,ids,-2:]
    def average(values,weights):
        return np.einsum("i,ifh->fh",weights,values[fit])
    xx = average(data,proportion)
    xy = average(cross,proportion)
    if state is not None:
        weighted = proportion*state[fit]
        mixed = average(data,weighted)
        xx = np.block([[xx,mixed],[mixed,average(data,weighted*state[fit])]])
        xy = np.concatenate([xy,average(cross,weighted)])
    ridge = .03*np.maximum(np.diag(xx),np.diag(xx).mean()*.001)
    w = np.linalg.solve(xx+np.diag(ridge)+np.eye(len(xx))*1e-17,xy)
    per_case = np.broadcast_to(w[:len(ids)],(len(test),len(ids),2))
    if state is not None:
        per_case = per_case+state[test,None,None]*w[len(ids):]
    dot = .5*np.einsum("nfc,nfc->n",per_case,cross[test])
    power = .5*np.einsum("nfc,nfg,ngc->n",per_case,data[test],per_case)
    return dot,power,w


def fit_cases(rows,matrices,signatures):
    metadata = {r["file"]:r["aoa"] for r in records("train")}
    angles = rows.file.map(metadata).to_numpy()
    regimes = sorted(rows.condition.unique())
    scores, fits, angles_used = [], [], []
    for (seed,t),part in rows.groupby(["seed","t"]):
        positions = part.index.to_numpy()
        block = part.reset_index(drop=True)
        for fold in range(5):
            held = regimes[fold::5]
            fit = np.flatnonzero(~block.condition.isin(held))
            test = np.flatnonzero(block.condition.isin(held))
            train = block.iloc[fit]
            q = 1/(train.groupby("file").file.transform("size") *
                   train.groupby("condition").file.transform("nunique") * train.condition.nunique())
            q = q.to_numpy()
            actual = angles[positions]
            inferred = predict_angle(signatures[positions],actual,fit)
            shuffled = rotated_conditions(block,inferred,129+seed)
            fields = dict(pooled=None,prefix=inferred,shuffled=shuffled,known=actual)
            conditions = {}
            for kind,value in fields.items():
                if value is None:
                    conditions[kind] = None
                else:
                    mean = q@value[fit]
                    std = np.sqrt(q@(value[fit]-mean)**2)
                    conditions[kind] = (value-mean)/max(std,1e-6)
            angles_used.append(block.iloc[test].assign(fold=fold,actual=actual[test],
                                                       inferred=inferred[test],shuffled=shuffled[test]))
            for j,band in enumerate(BANDS):
                m = matrices[positions,j]
                truth = m[test,-2:,-2:].diagonal(axis1=-2,axis2=-1).mean(1)
                for order in ("current","ordered","reverse"):
                    ids = feature_ids(order)
                    for kind,state in conditions.items():
                        dot,power,w = score_band(m,ids,fit,test,q,state)
                        name = kind+"_"+order
                        scores.append(block.iloc[test].assign(fold=fold,band=band,arm=name,error_power=truth,
                                                              dot=dot,power=power,gain=2*dot-power))
                        fits.append(dict(seed=int(seed),t=int(t),held_Re=held,band=band,arm=name,
                                         coefficients=w.tolist()))
    return pd.concat(scores,ignore_index=True),pd.concat(angles_used,ignore_index=True),fits


if __name__=="__main__":
    configure("cuda")
    descriptors = []
    def measure(x,history,native,issued,truth):
        descriptors.append(prefix_signature(x))
        return grams(native,issued,truth)
    rows,matrices = collect(measure)
    scores,conditions,fits = fit_cases(rows,matrices,np.concatenate(descriptors))
    path = ROOT/"results"
    conditions.to_csv(path/"full_residual_conditioned_order_angles.csv.gz",index=False)
    scores.to_csv(path/"full_residual_conditioned_order_source.csv.gz",index=False)
    (ROOT/"weights/full_residual_conditioned_order.json").write_text(json.dumps(fits,separators=(",",":"))+"\n")
    summary = summarize(scores)
    summary.to_csv(path/"full_residual_conditioned_order_summary.csv",index=False)
    print(summary.query('condition=="equal_Re" and band=="all"').pivot_table(
        index=["seed","t"],columns="arm",values="gain_pct").round(4).to_string(),flush=True)
