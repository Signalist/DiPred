"""Cross-Re donor timing diagnostic on the remaining signed wave of an actual strong release."""
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_rate_transfer import coefficients, design, moments
from .single_forecast import Forecast
from wake_audit.evaluate import configure


def block_wave(value):
    n,c,t,h,w = value.shape
    coarse = F.avg_pool2d(value.flatten(1,2),4).reshape(n,c,t//20,4,5,h//4,w//4).mean(4)
    return (coarse-coarse.mean(3,keepdim=True)).permute(0,2,3,1,4,5).cpu().numpy()


@torch.inference_mode()
def run():
    data = Episodes("dipred","fit")
    pairs = pd.read_csv(ROOT/"results/full_residual_rate_law_source.csv").query('clock=="fixed" and component=="full"')
    matched = {(name,h):list(group.itertuples()) for (name,h),group in pairs.groupby(["file","half"])}
    @lru_cache(None)
    def fitting(name, half, quarters):
        a = data.arrays[name].transpose(1,0,2,3)
        m = len(a)//2
        a = a[:m] if half==0 else a[m:]
        coarse = a.reshape(len(a),2,8,4,16,4).mean((3,5))
        xx,xy,_ = moments(coarse,quarters)
        return coefficients(xx,xy)

    model = Forecast()
    records = []
    for seed in (42,7):
        rng = np.random.default_rng(seed)
        cases = []
        for r in data.rows:
            bounds = (0,r["frames"]//2,r["frames"])
            for half in (0,1):
                if (r["file"],half) not in matched:
                    continue
                divisions = np.linspace(bounds[half],bounds[half+1]-80+1,4,dtype=int)
                for lo,hi in zip(divisions[:-1],divisions[1:]):
                    cases.append(dict(r,half=half,start=int(rng.integers(lo,hi))))
        for batch in groups(cases,5):
            seq = data.load(batch,60)
            x = seq[:,:,:20].contiguous()
            last = x
            def issued(t,h,v):
                nonlocal last
                assert torch.equal(last,h)
                last = v
            pred = predict_without_source_donors(model,x,3,batch,issued)
            design_x = block_wave(x)[:,0]
            p = block_wave(pred)
            truth = seq[:,:,20:]
            error = block_wave(truth-pred)
            mse = (truth-pred).unflatten(2,(3,20)).square().mean((1,3,4,5)).cpu().numpy()
            for i,r in enumerate(batch):
                z = design(design_x[i:i+1])
                for pair in matched[r["file"],r["half"]]:
                    for clock,quarters in (("fixed",4),("scaled",int(4*pair.rate))):
                        w = fitting(pair.donor,1-r["half"],quarters)
                        q = (z@w).reshape(8,16,3,4,2).transpose(2,3,4,0,1)
                        for j,(v,e,law) in enumerate(zip(p[i],error[i],q)):
                            assert abs(float(law.mean(0).max())) < 1e-6
                            features = np.stack([v.ravel(),law.ravel(),law[::-1].ravel(),e.ravel()]).astype("float64")
                            gram = features@features.T/features.shape[1]
                            records.append(dict(seed=seed,condition=pair.condition,file=r["file"],half=r["half"],
                                                origin=r["start"],donor=pair.donor,donor_Re=pair.donor_Re,
                                                rate=pair.rate,clock=clock,window=j+1,mse=mse[i,j],
                                                **{f"m{k}{l}":gram[k,l] for k in range(4) for l in range(k,4)}))
        print("strong source histories", seed, len(cases),flush=True)
    return pd.DataFrame(records)


def score(d):
    regimes = sorted(d.condition.unique())
    out = []
    cols = [f"m{k}{l}" for k in range(4) for l in range(k,4)]
    for (seed,win,rate,clock),part in d.groupby(["seed","window","rate","clock"]):
        for fold in range(5):
            held = regimes[fold::5]
            fit = part[~part.condition.isin(held) & ~part.donor_Re.isin(held)]
            test = part[part.condition.isin(held)]
            avg = fit.groupby(["condition","file"])[cols].mean().groupby("condition").mean().mean()
            for arm,ids in (("issued",[0]),("joint",[0,1]),("reverse",[0,2])):
                xx = np.array([[avg[f"m{min(k,l)}{max(k,l)}"] for l in ids] for k in ids])
                xy = np.array([avg[f"m{k}3"] for k in ids])
                w = np.linalg.solve(xx+np.diag(.03*xx.diagonal()+1e-14),xy)
                z = test.copy()
                z["power"] = sum(w[i]*w[j]*z[f"m{min(k,l)}{max(k,l)}"]
                                 for i,k in enumerate(ids) for j,l in enumerate(ids))
                z["dot"] = sum(w[i]*z[f"m{k}3"] for i,k in enumerate(ids))
                z["gain"] = 2*z["dot"]-z.power
                out.append(z.assign(arm=arm,fold=fold,issued_weight=w[0],law_weight=w[-1] if len(w)>1 else 0))
    return pd.concat(out,ignore_index=True)


if __name__=="__main__":
    configure("cuda")
    raw = run()
    results = score(raw)
    results.to_csv(ROOT/"results/full_residual_rate_remainder_source.csv.gz",index=False)
    keys = ["seed","window","rate","clock","arm"]
    cols = ["mse","gain","m33","power","dot"]
    per_re = results.groupby(keys+["condition","file"])[cols].mean().groupby(keys+["condition"]).mean()
    macro = per_re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s = pd.concat([per_re,macro]).reset_index()
    s["gain_pct"] = 100*s.gain/s.mse
    s["coarse_wave_gain_pct"] = 100*s.gain/s.m33
    s.to_csv(ROOT/"results/full_residual_rate_remainder_summary.csv",index=False)
    print(s.query('condition=="equal_Re" and window==2').pivot_table(
        index=["seed","rate","clock"],columns="arm",values="gain_pct").to_string(),flush=True)
