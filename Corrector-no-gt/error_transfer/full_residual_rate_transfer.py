"""Test the measured clock on signed future velocities, using source data only."""
from functools import lru_cache

import h5py
import numpy as np
import pandas as pd

from flow import RAW, records
from .data import ROOT


def coarse_files():
    arrays = {}
    for r in records("train"):
        with h5py.File(RAW/r["file"]) as data:
            seq = np.stack([data[c][:,::2,::2] for c in ("u","v")],1)
        # Coherent patches on the same 32x64 evaluation grid.
        arrays[r["file"]] = seq.reshape(len(seq),2,8,4,16,4).mean((3,5))
    return arrays


def design(centered):
    x = centered.reshape(len(centered),8,8,16)
    col = np.arange(16)
    z = np.concatenate([x[:,:,:,np.clip(col+delta,0,15)] for delta in (-6,-3,-1,0,1,3,6)],axis=1)
    return z.transpose(0,2,3,1).reshape(-1,z.shape[1])


def coefficients(xx, xy):
    ridge = .05*np.maximum(np.diag(xx),np.trace(xx)/len(xx)*.01)
    return np.linalg.solve(xx+np.diag(ridge)+1e-15*np.eye(len(xx)),xy)


def moments(seq, quarters):
    # Identical observed source origins at all rates. The fractions are exact
    # overlaps of physical time bins, matching the training transformation.
    starts = np.arange(0, len(seq)-100+1, 10)
    ticks = np.arange(80)*quarters
    left = ticks//4
    fraction = (quarters-np.minimum(quarters,4-ticks%4))/quarters
    i = starts[:,None] + left[None]
    v = seq[i]*(1-fraction[None,:,None,None,None]) + seq[np.minimum(i+1,len(seq)-1)]*fraction[None,:,None,None,None]
    windows = v.reshape(len(starts),4,4,5,2,8,16).mean(3)
    windows -= windows.mean(2,keepdims=True)
    z = design(windows[:,0])
    yy = windows[:,1:].transpose(0,4,5,1,2,3).reshape(len(z),24)
    return z.T @ z/len(z), z.T @ yy/len(z), np.mean(yy**2,axis=0)


def evaluate():
    arrays = coarse_files()
    pairs = pd.read_csv(ROOT/"results/full_residual_rate_law_source.csv")
    pairs = pairs[(pairs.clock=="fixed") & (pairs.component=="full")]
    @lru_cache(None)
    def stats(filename, half, quarters):
        seq = arrays[filename]
        m = len(seq)//2
        return moments(seq[:m] if half==0 else seq[m:], quarters)
    out = []
    for row in pairs.itertuples():
        tx, ty, base = stats(row.file, row.half, 4)
        assert row.donor != row.file and row.donor_Re != row.condition
        for clock, quarters in (("fixed",4),("scaled",int(4*row.rate))):
            xx, xy, _ = stats(row.donor,1-row.half,quarters)
            w = coefficients(xx,xy)
            cross = (ty*w).sum(0)
            pow_ = (w*(tx@w)).sum(0)
            for j in range(3):
                sl = slice(8*j,8*j+8)
                out.append(dict(file=row.file,condition=row.condition,half=row.half,donor=row.donor,
                                donor_Re=row.donor_Re,rate=row.rate,ratio=row.ratio,window=j+1,clock=clock,truth=base[sl].mean(),
                                dot=cross[sl].mean(),power=pow_[sl].mean(),
                                mse=(base[sl]+pow_[sl]-2*cross[sl]).mean()))
    d = pd.DataFrame(out)
    d.to_csv(ROOT/"results/full_residual_rate_transfer_source.csv",index=False)
    summarize(d)


def summarize(d):
    idx = ["window","rate","clock"]
    num = ["truth","dot","power","mse"]
    # Calibrate a scalar on other source regimes only. A held regime cannot
    # occur as a target or as a donor in a calibration example.
    all_regs = sorted(d.condition.unique())
    calibrated = []
    for k in range(5):
        held = all_regs[k::5]
        fit = d[~d.condition.isin(held) & ~d.donor_Re.isin(held)]
        avg = fit.groupby(idx+["condition","file"])[["dot","power"]].mean().groupby(
            idx+["condition"]).mean().groupby(idx).mean()
        gain = (avg["dot"]/avg.power.clip(lower=1e-16)).rename("gain")
        test = d[d.condition.isin(held)].join(gain,on=idx).copy()
        assert np.isfinite(test.gain).all()
        test["fold"] = k
        test["calibrated_mse"] = test.truth-2*test.gain*test["dot"]+test.gain**2*test.power
        calibrated.append(test)
    d = pd.concat(calibrated)
    d.to_csv(ROOT/"results/full_residual_rate_transfer_calibration.csv",index=False)
    num.append("calibrated_mse")
    per_re = d.groupby(idx+["condition","file"])[num].mean().groupby(idx+["condition"]).mean()
    macro = per_re.groupby(idx).mean().assign(condition="equal_Re").set_index("condition",append=True)
    summary = pd.concat([per_re,macro]).reset_index()
    summary["skill_pct"] = 100*(1-summary.mse/summary.truth)
    summary["calibrated_skill_pct"] = 100*(1-summary.calibrated_mse/summary.truth)
    summary["correlation"] = summary["dot"]/np.sqrt(summary.truth*summary.power)
    summary.to_csv(ROOT/"results/full_residual_rate_transfer_summary.csv",index=False)
    print(summary.query('condition=="equal_Re"')[idx+["skill_pct","calibrated_skill_pct","correlation"]].to_string(index=False))


if __name__=="__main__":
    evaluate()
