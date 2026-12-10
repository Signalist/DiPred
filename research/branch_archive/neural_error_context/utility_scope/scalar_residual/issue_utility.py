"""Issue two-fold-excluded scalar and spatial endpoints and their exact losses."""

import argparse
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from blend_state_model import build
from fit_anchor import OUT as PRIOR, contexts_source, packet
from fit_blend import constants, draws, fit_one
from fit_dynamic import setup
from fit_history_action import history_batch
from fit_phase import GZIP, save, trusted
from inspect_directions import predict as point
from issue_anchor import data, index_record, load_bundle, predict as upstream
from kinematics_data import digest

HERE = Path(__file__).resolve().parent
OUT = HERE / "utility_issuance"
SEED = 42
FIELDS = ("mse", "first", "early5", "late5", "dynamic", "mean_field", "lag1", "lag4")


def measure(q, d, dims):
    return (q.square().mean(dims), (2*q*d).mean(dims), d.square().mean(dims))


def lag(x, amount):
    return x[:, :, amount:] - x[:, :, :-amount]


def centre(x):
    return x.mean(dim=2, keepdim=True)


def average(x):
    return x.square().mean((1, 2, 3, 4)).sqrt()


def cosine(x, y):
    dims = (1, 2, 3, 4)
    return (x*y).mean(dims)/(average(x)*average(y)).clamp_min(1e-12)


@torch.inference_mode()
def observe(raw, idx, action, p):
    x = raw["x"][idx].cuda()
    e = raw["signed"][idx].cuda()
    dx = lag(x, 1)
    recent = dx[:, :, -4:]
    dx_coarse = torch.nn.functional.avg_pool3d(recent, (1,4,4))
    previous = dx[:, :, -8:-4]
    a = p.centre[idx]
    history_to_native = p.axis[idx] / 2
    scale = average(x).clamp_min(.003)
    norm = lambda d: (average(d)/scale).log1p()
    return dict(persistence=norm(recent), activity=norm(dx), temporal_curvature=norm(lag(dx,1)),
                rel_activity=cosine(recent,previous), issue_disagreement=norm(action),
                point_disagreement=norm(history_to_native), scalar_motion=norm(lag(a,1)),
                past_signed_size=norm(e), sign_to_motion=cosine(e,dx_coarse),
                sign_persistence=cosine(e[:,:,1:],e[:,:,:-1]),
                sign_temporal_concentration=norm(e[:,:,2:])-norm(e[:,:,:2]),
                motion_norm_concentration=norm(recent[:,:,2:])-norm(recent[:,:,:2]),
                motion_persistence=cosine(recent[:,:,1:],recent[:,:,:-1]))


@torch.inference_mode()
def evaluate(rows, raw, p, idx, folder):
    a = point(p, "scalar_mix", folder / "scalar_mix", idx)
    b = point(p, "native_free", folder / "native_free", idx)
    d = b-a
    y = raw["y"][idx].cuda()
    e = y-a
    parts = {
        "mse": (e,d),
        "first": (e[:,:,:1],d[:,:,:1]),
        "early5": (e[:,:,:5],d[:,:,:5]),
        "late5": (e[:,:,-5:],d[:,:,-5:]),
        "dynamic": (e-centre(e),d-centre(d)),
        "mean_field": (centre(e),centre(d)),
        "lag1": (lag(e,1),lag(d,1)),
        "lag4": (lag(e,4),lag(d,4)),
    }
    metrics = {}
    axes = (1,2,3,4)
    for metric, (x,h) in parts.items():
        metrics.update({f"{metric}_{k}": v.cpu().numpy() for k,v in zip("cbd",measure(x,h,axes))})
    c, ab, dd = (metrics[f"mse_{k}"] for k in "cbd")
    np.testing.assert_allclose(c-ab+dd,(y-b).square().mean(axes).cpu().numpy(),rtol=1e-5,atol=2e-8)
    values = {k: v.cpu().numpy() for k,v in observe(raw,idx,d,replace(p,centre=a)).items()} if len(idx)==len(rows) else None
    if values is None:
        ids = np.arange(len(idx))
        r = {k: v[idx] for k,v in raw.items() if torch.is_tensor(v) and len(v)==len(rows)}
        values = {k:v.cpu().numpy() for k,v in observe(r,ids,d,replace(p,centre=a,axis=p.axis[idx])).items()}
    assert all(np.isfinite(v).all() for v in values.values())
    return rows.iloc[idx][["domain","panel","file","fold","rate","origin","input_sha256"]].assign(**metrics,**values)


def nested(rows, raw, stamp, skip, weights):
    train = np.flatnonzero(~rows.fold.isin(skip))
    held = np.flatnonzero(rows.fold.isin(skip))
    old, parent = load_bundle("pair_%d_%d" % skip,stamp)
    assert np.array_equal(old["ids"].numpy(),held)
    from_training = upstream(build(raw),history_batch(raw),(weights/"point_history",weights/"point_signed"),train)
    fields = {}
    for k in ("h","s"):
        z = torch.empty_like(raw["y"])
        z[train],z[held] = from_training[k].cpu(),old[k]
        fields[k] = z
    p = packet(raw,fields)
    y = raw["y"].cuda()
    schedule = draws(rows,train,SEED)
    assert not rows.fold.iloc[schedule.ravel()].isin(skip).any()
    loss, risk = constants(rows,p,y,train)
    path = OUT / ("pair_%d_%d" % skip)
    path.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"source_index":schedule.ravel()}).to_csv(path/"draws.csv.gz",index=False,compression=GZIP)
    definition = path/"definition.json"
    write(definition,dict(exclusion=list(skip),source=stamp,issued=parent,risk=risk,
                          schedule=digest(path/"draws.csv.gz"),protocol=digest(HERE/"UTILITY_PROTOCOL.md"),seed=SEED))
    for name, arm, b in (("scalar_mix","scalar",p),("native_free","signed",replace(p,axis=torch.zeros_like(p.axis)))):
        fit_one(path/name,b,y,loss,schedule,arm,SEED,digest(definition))
    v = evaluate(rows,raw,p,held,path)
    v.to_csv(path/"windows.csv.gz",index=False,compression=GZIP)
    save(path,train_folds=sorted(set(rows.fold.iloc[train])),definition=digest(definition),windows=len(v),updates=960,
         new_native_denoises=0,new_confirmation_opened=0)
    print("pair",skip,"issued",len(v),flush=True)


def release(rows, raw, stamp):
    path = OUT/"release"
    path.mkdir(parents=True,exist_ok=True)
    result, receipts = [], {}
    for fold in range(4):
        _,_,cases=contexts_source(rows,raw,stamp,fold)
        scope,r,raw_,book,ids,_=cases[1]
        assert scope=="source_released"
        root=PRIOR/str(SEED)/str(fold)
        result.append(evaluate(r,raw_,packet(raw_,book),ids,root))
        receipts[fold] = digest(root/"receipt.json")
    all_=pd.concat(result,ignore_index=True)
    all_.to_csv(path/"windows.csv.gz",index=False,compression=GZIP)
    save(path,source=stamp,release_fits=receipts,windows=len(all_),updates=0,
         new_native_denoises=0,new_confirmation_opened=0)
    print("release issued",len(all_),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("pairs","release"),required=True)
    args=parser.parse_args()
    setup()
    rows,raw,stamp=data("source")
    if args.mode=="release":
        release(rows,raw,stamp)
    else:
        bank=index_record()
        for skip in combinations(range(4),2):
            nested(rows,raw,stamp,skip,bank[skip])
