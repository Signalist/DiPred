"""Fit Reynolds-held forcing readouts using only already-observed velocity windows."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file
from audit_coverage import HELD, ROOT, SOURCE, label
from fit_horizon_state import save_receipt
from hidden_cache import tensor_keys
from issue_base_broad import original_issued
from issue_direction_panel import KEYS,TAG
from measured_replay import observations
from ridge_data import FOLDS
from score_components import checked

OUT = ROOT/"frequency_probe"
ARMS = ("mean", "activity", "ordered", "shuffled")
REGULARIZATION = (.01,.1,1.,10.,100.)
HARMONICS = np.arange(5,15)*.1


def describe(velocity,rates,shuffle=False):
    """Both views receive the same unordered activity and coarse physical grid."""
    cells = F.avg_pool3d(velocity,(1,8,8)).permute(0,2,1,3,4).reshape(len(velocity),20,-1).double().cpu().numpy()
    smooth = cells - cells.mean(axis=1,keepdims=True)
    rms = np.sqrt(np.mean(smooth**2,axis=1))
    rows = np.column_stack((.02*rates, cells.mean(axis=1), np.log(rms+1e-5)))
    signal = smooth/np.maximum(rms[:,None,:],1e-5)
    if shuffle:
        # One fixed permutation is applied jointly across all velocity sites.
        signal = signal[:,np.random.default_rng(742).permutation(20),:]
    temporal = np.empty((len(rows),5*cells.shape[-1]+len(HARMONICS)))
    for cadence in (1,2):
        indices = rates==cadence
        if not indices.any():
            continue
        x = signal[indices]
        t = (np.arange(20)-9.5)*.02*cadence
        poly = np.linalg.qr(np.column_stack((np.ones_like(t),t,t**2,t**3)))[0][:,1:]
        moments = (np.einsum("tj,ntk->njk",poly,x)**2/20).reshape(len(x),-1)
        lags = []
        for time_step in (.08,.16):
            lag = round(time_step/(.02*cadence))
            lags.append(np.mean((x[:,lag:]-x[:,:-lag])**2,axis=1))
        profiles = []
        for f in HARMONICS:
            phase = 2*np.pi*f*t
            q = np.linalg.qr(np.column_stack((np.ones_like(t),np.sin(phase),np.cos(phase))))[0][:,1:]
            profiles.append((np.einsum("tj,ntk->njk",q,x)**2).mean(axis=(1,2))/10)
        temporal[indices] = np.column_stack((moments,*lags,np.column_stack(profiles)))
    assert np.isfinite(temporal).all()
    return rows,np.column_stack((rows,temporal))


def weighted_fit(x, metadata, alpha):
    weights = 1/metadata.file.map(metadata.file.value_counts()).to_numpy(dtype=float)
    weights /= weights.sum()
    target = metadata.forcing_hz.to_numpy()
    mean = weights@x
    center = weights@target
    scale = np.sqrt(weights@((x-mean)**2)).clip(1e-8)
    code = (x-mean)/scale/np.sqrt(x.shape[1])
    mass = weights**.5
    dual = code * mass[:,None]
    coef = dual.T@np.linalg.solve(dual@dual.T+alpha*np.eye(len(x)),(target-center)*mass)
    return mean,scale,center,coef


def predict(estimator,x):
    center,scale,offset,coef = estimator
    return (offset+(x-center)/scale@coef/np.sqrt(x.shape[1])).clip(.5,1.4)


def fit_inner(x,rf):
    groups = rf.group.to_numpy()
    folds = sorted(set(groups))
    assert len(folds)>=2
    values = np.empty((len(rf),len(REGULARIZATION)))
    for g in folds:
        held = groups==g
        for j,alpha in enumerate(REGULARIZATION):
            values[held,j] = predict(weighted_fit(x[~held],rf[~held],alpha),x[held])
    error = np.abs(values-rf.forcing_hz.to_numpy()[:,None])
    chosen = int(pd.DataFrame(error).groupby(rf.file.to_numpy()).mean().mean().argmin())
    return REGULARIZATION[chosen]


def read_sets():
    source = label(checked(SOURCE,"source_roster.csv"))
    issued = label(checked(HELD,"windows.csv"))
    archived = original_issued()
    dev,_ = observations()
    held = dev[TAG]
    issued = issued.merge(held["rows"][KEYS].assign(source_row=held["rows"].index),on=KEYS,
                           validate="one_to_one",how="left")
    assert issued.source_row.notna().all()
    assert tensor_keys(held["x"][issued.source_row.to_list()])==issued.past_sha256.to_list()
    source_keys = tensor_keys(archived["x"])
    assert [source_keys[k] for k in source.source_row] == source.observed_sha256.to_list()
    return source,issued,archived["x"],held["x"]


def views(x,rows):
    arr = x[rows.source_row.to_list()]
    rates = rows.rate.to_numpy()
    a,b = describe(arr,rates)
    c,d = describe(arr,rates,shuffle=True)
    np.testing.assert_array_equal(a,c)
    return dict(activity=a,ordered=b,shuffled=d)


def metrics(frame):
    raw = frame.assign(ae=(frame.predicted_hz-frame.forcing_hz).abs(),
                       se=(frame.predicted_hz-frame.forcing_hz)**2)
    results = []
    for view,mask in (("all",raw.index==raw.index),("seen",raw.frequency_seen),("unseen",~raw.frequency_seen)):
        selected = raw[mask]
        for (part,arm,rate),group in selected.groupby(["part","arm","rate"]):
            f = group.groupby("file")[["ae","se"]].mean()
            results.append(dict(view=view,part=part,arm=arm,rate=rate,windows=len(group),files=len(f),
                                mae_hz=f.ae.mean(),rmse_hz=np.sqrt(f.se.mean())))
        for (part,arm),group in selected.groupby(["part","arm"]):
            f = group.groupby("file")[["ae","se"]].mean()
            results.append(dict(view=view,part=part,arm=arm,rate=0,windows=len(group),files=len(f),
                                mae_hz=f.ae.mean(),rmse_hz=np.sqrt(f.se.mean())))
    return pd.DataFrame(results)


def run():
    source,held,observed,query = read_sets()
    OUT.mkdir(exist_ok=True)
    fits,rules = {},[]
    scored = []
    for fold,group in enumerate(FOLDS):
        train = source[source.fold.eq(fold)].reset_index(drop=True)
        test = held[held.fold.eq(fold)].reset_index(drop=True)
        assert set(train.group).isdisjoint(group) and set(test.group).issubset(group)
        a,b = views(observed,train),views(query,test)
        for arm in ARMS:
            inner_prediction = np.empty(len(train))
            within = train.group.to_numpy()
            if arm=="mean":
                alpha = None
                for g in sorted(set(within)):
                    origin = train[within!=g].drop_duplicates("file")
                    inner_prediction[within==g] = origin.forcing_hz.mean()
                prediction = np.full(len(test),train.drop_duplicates("file").forcing_hz.mean())
            else:
                alpha = fit_inner(a[arm],train)
                for g in sorted(set(within)):
                    keep = within!=g
                    selected_alpha = fit_inner(a[arm][keep],train[keep])
                    fitted = weighted_fit(a[arm][keep],train[keep],selected_alpha)
                    inner_prediction[~keep] = predict(fitted,a[arm][~keep])
                estimator = weighted_fit(a[arm],train,alpha)
                prediction = predict(estimator,b[arm])
                for j,param in enumerate(estimator):
                    fits[f"{fold}_{arm}_{j}"] = param
            for part,item,value in (("source_inner",train,inner_prediction),("held",test,prediction)):
                data = item[["fold","file","group","rate","boundary","source_row","forcing_hz"]]
                scored.append(data.assign(part=part,arm=arm,predicted_hz=value,
                                          frequency_seen=item.forcing_hz.isin(set(train.forcing_hz))))
            rules.append(dict(fold=fold,arm=arm,alpha=alpha,source_groups=len(set(within))))
        print(f"Fold {fold} trained on {train.file.nunique()} originals and scored on {test.file.nunique()}",flush=True)
    raw = pd.concat(scored,ignore_index=True)
    assert not raw.duplicated(["part","fold","arm",*KEYS]).any()
    raw.to_csv(OUT/"predictions.csv",index=False)
    summary = metrics(raw)
    summary.to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(rules).to_csv(OUT/"choices.csv",index=False)
    np.savez_compressed(OUT/"state.npz",**fits)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),protocol=sha_file(ROOT/"PROBE_PROTOCOL.md"),
                 source=sha_file(SOURCE/"receipt.json"),held=sha_file(HELD/"receipt.json"),
                 future_velocity_reads=0,independent_confirmation_opened=0,native_denoises=0)
    print(summary.query("part=='held'").round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    run()
