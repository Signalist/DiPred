"""Quantify offline mean and dynamic complementarity of two trained points."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from context_data import SEEDS, SIGNED
from fit_dynamic import setup
from fit_members import HERE
from fit_phase import GZIP, save, trusted
from fit_regime_coverage import load_source_model
from fit_shear_transfer import HISTORY, OUT as SHEAR, banks, features
from kinematics_data import digest
from phase_corrector import predict
from score_phase import pairs

OUT = SHEAR/"complementarity"
BASES = ("strict_history",HISTORY)
MODES = ("native_point","history_point","half_mix","oracle_window","oracle_mean_dynamic")


def losses(y,native,history):
    def average(v):
        return v.mean((1,2,3,4),keepdim=True)

    def ideal(error,direction):
        numerator = average(error*direction)
        denominator = average(direction.square())
        return (numerator/denominator.clamp_min(1e-20)).clamp(0,1)

    e = y-history
    d = native-history
    mean_d = d.mean(dim=2,keepdim=True)
    dynamic_d = d-mean_d
    mean_e = e.mean(dim=2,keepdim=True)
    dynamic_e = e-mean_e
    c = ideal(e,d)
    c_mean = ideal(mean_e,mean_d)
    c_dyn = ideal(dynamic_e,dynamic_d)
    points = dict(zip(MODES,(native,history,history+.5*d,history+c*d,history+c_mean*mean_d+c_dyn*dynamic_d)))
    output = {}
    for name,p in points.items():
        a = y-p
        dm = a.mean(2,keepdim=True)
        output[name] = dict(mse=average(a.square()).flatten().cpu().numpy(),
                            mean_field=average(dm.square()).flatten().cpu().numpy(),
                            dynamic=average((a-dm).square()).flatten().cpu().numpy())
    for name in ("native_point","history_point","half_mix"):
        assert np.all(output["oracle_window"]["mse"]<=output[name]["mse"]+2e-8)
    assert np.all(output["oracle_mean_dynamic"]["mse"]<=output["oracle_window"]["mse"]+2e-8)
    summary = dict(window_weight=c.flatten().cpu().numpy(),mean_weight=c_mean.flatten().cpu().numpy(),
                   dynamic_weight=c_dyn.flatten().cpu().numpy(),direction_energy=average(d.square()).flatten().cpu().numpy(),
                   direction_inner=average(e*d).flatten().cpu().numpy())
    return output,summary


@torch.inference_mode()
def rows(seeds,held,anchor):
    log,weight_log,ids = [],[],{}
    cols = ["domain","file","member","origin","panel","phase","role","rate","stratum","input_sha256"]
    packs = [(r,bank,{arm:features(arm,bank,r,anchor)[0] for arm in (SIGNED,HISTORY)}) for r,bank in held]
    for seed in seeds:
        folder = SHEAR/str(seed)
        for name in (SIGNED,HISTORY):
            trusted(folder/name,"step480.pt")
        ids[seed] = {arm:digest(folder/arm/"receipt.json") for arm in (SIGNED,HISTORY)}
        for r,v,feature in packs:
            result = {}
            for name,p in feature.items():
                model = load_source_model(folder/name,p.shared.shape[1],480)
                result[name] = predict(model,p,SIGNED)
            y = v["y"].cuda()
            for name in BASES:
                reference = result[HISTORY] if name==HISTORY else v[name].cuda()
                q,s = losses(y,result[SIGNED],reference)
                for method,mes in q.items():
                    log.append(r[cols].assign(seed=seed,history=name,arm=method,**mes))
                weight_log.append(r[cols].assign(seed=seed,history=name,**s))
    return pd.concat(log,ignore_index=True),pd.concat(weight_log,ignore_index=True),ids


def score(raw,weights):
    dims = ["domain","panel","history"]
    rng = np.random.default_rng(487319)
    metrics = ["mse","mean_field","dynamic"]
    f = raw.groupby([*dims,"arm","file"])[metrics].mean()
    results = []
    for keys,p in f.groupby(level=dims):
        a = p.droplevel(dims)
        for mode in ("native_point","half_mix","oracle_window","oracle_mean_dynamic"):
            for ref in ("native_point","history_point","half_mix"):
                if ref==mode:
                    continue
                for k in metrics:
                    if (s:=pairs(a.loc[mode],a.loc[ref],k,rng)):
                        results.append(dict(zip(dims,keys),arm=mode,ref=ref,metric=k,**s))
    result = pd.DataFrame(results)
    result.to_csv(OUT/"paired.csv",index=False)
    f.reset_index().to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    values = ["window_weight","mean_weight","dynamic_weight","direction_energy","direction_inner"]
    weights.groupby([*dims,"file"])[values].mean().groupby(level=dims).mean().reset_index().to_csv(OUT/"weights.csv",index=False)
    print(result.query('metric=="mse" and history=="strict_history" and ref=="history_point" and domain!="source"')[
        ["domain","panel","arm","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    args = p.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    _,_,_,held,anchor,_,identity = banks()
    raw,w,receipts = rows(args.seeds,held,anchor)
    raw.to_csv(OUT/"offline_windows.csv.gz",index=False,compression=GZIP)
    w.to_csv(OUT/"offline_oracle_weights.csv.gz",index=False,compression=GZIP)
    score(raw,w)
    save(OUT,code=digest(Path(__file__)),fits=receipts,data=identity,seeds=args.seeds,offline_truth_only=True,
         new_native_denoises=0,new_confirmation_opened=0)
