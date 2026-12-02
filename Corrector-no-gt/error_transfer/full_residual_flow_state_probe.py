"""Can a measured prefix identify geometry, and does matching geometry transfer signed dynamics?"""
from functools import lru_cache
import numpy as np
import pandas as pd
from flow import records
from .data import ROOT
from .full_residual_rate_transfer import coarse_files, coefficients, moments


def angle_probe(arrays, meta):
    rows, features = [], []
    for name, seq in arrays.items():
        for s in np.linspace(0,len(seq)-220,4,dtype=int):
            x = seq[s:s+20].astype(np.float64)
            speed = np.sqrt(np.mean(np.sum(x*x,axis=1)))
            mu = x.mean(0)/speed
            amp = x.std(0)/speed
            features.append(np.stack((mu,amp)).reshape(2,2,4,2,8,2).mean((3,5)).ravel())
            rows.append(dict(file=name,re=meta[name]["re"],angle=meta[name]["aoa"],origin=s))
    z = np.array(features)
    table = pd.DataFrame(rows)
    table["prediction"] = np.nan
    table["train_average"] = np.nan
    for held in table.re.unique():
        test = table.re==held
        fit = ~test
        v = (z-z[fit].mean(0))/z[fit].std(0).clip(.01)
        y = table.angle.to_numpy()
        bias = y[fit].mean()
        xx = v[fit].T@v[fit]
        w = np.linalg.solve(xx+np.eye(len(xx))*.1*len(y[fit]),v[fit].T@(y[fit]-bias))
        table.loc[test,"prediction"] = bias+v[test]@w
        table.loc[test,"train_average"] = bias
    table["absolute_error"] = abs(table.prediction-table.angle)
    table["constant_error"] = abs(table.train_average-table.angle)
    return table


def transfer(arrays, meta):
    pairs = pd.read_csv(ROOT/"results/full_residual_rate_law_source.csv").query('clock=="fixed" and component=="full"')
    @lru_cache(None)
    def stat(name, half, quarters):
        seq = arrays[name]
        m = len(seq)//2
        return moments(seq[:m] if half==0 else seq[m:],quarters)
    rows = []
    for pair in pairs.itertuples():
        others = [r for r in meta.values() if r["re"]==pair.donor_Re and r["file"]!=pair.donor]
        # Average all alternative donor angles within each distance class.
        for kind,donors in (("same",[meta[pair.donor]]),
                            ("near",[r for r in others if abs(r["aoa"]-pair.angle)==5]),
                            ("far",[r for r in others if abs(r["aoa"]-pair.angle)>=10])):
            if not donors:
                continue
            xx,xy,truth = stat(pair.file,pair.half,4)
            for donor in donors:
                fx,fy,_ = stat(donor["file"],1-pair.half,int(pair.rate*4))
                w = coefficients(fx,fy)
                dot = (w*xy).sum(0)
                power = (w*(xx@w)).sum(0)
                for j in range(3):
                    v = slice(8*j,8*j+8)
                    rows.append(dict(file=pair.file,condition=pair.condition,half=pair.half,
                                     rate=pair.rate,kind=kind,donor=donor["file"],donor_Re=donor["re"],
                                     window=j+1,truth=float(truth[v].mean()),dot=float(dot[v].mean()),
                                     power=float(power[v].mean())))
    d = pd.DataFrame(rows)
    # The same target must be represented in all three comparisons.
    key = ["file","condition","half","rate","window"]
    counts = d.groupby(key).kind.transform("nunique")
    d = d[counts==3].copy()
    stacked = d.groupby(key+["kind"])[["truth","dot","power"]].mean()
    by = ["rate","window","kind"]
    summary = stacked.groupby(by+["condition","file"]).mean().groupby(by+["condition"]).mean().groupby(by).mean()
    summary["correlation"] = summary["dot"]/np.sqrt(summary.truth*summary.power)
    summary["skill_pct"] = 100*(2*summary["dot"]-summary.power)/summary.truth
    return d, summary


if __name__=="__main__":
    data = coarse_files()
    info = {r["file"]:r for r in records("train")}
    angles = angle_probe(data,info)
    angles.to_csv(ROOT/"results/full_residual_flow_state_prefix.csv",index=False)
    print("cross-Re mean angle errors",angles.groupby(["re","file"])[["absolute_error","constant_error"]].mean().groupby("re").mean().mean().to_dict(),flush=True)
    d,s = transfer(data,info)
    d.to_csv(ROOT/"results/full_residual_flow_state_transfer.csv.gz",index=False)
    s.to_csv(ROOT/"results/full_residual_flow_state_summary.csv")
    print(s[["correlation","skill_pct"]].round(4).to_string(),flush=True)
