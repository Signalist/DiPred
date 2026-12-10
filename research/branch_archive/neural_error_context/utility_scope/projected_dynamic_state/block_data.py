"""Reconstruct real frozen endpoints and orthogonal physical coordinates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from build_relative_source import ENDPOINTS, FOLDS, SEED, STEP, OUT as FOLDED
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from fit_regime_coverage import load_source_model
from fit_relative_probe import OUT as RELIABILITY
from fit_shear_transfer import HISTORY, OUT as FULL, banks, features
from kinematics_data import digest
from phase_corrector import predict
from strict_motion import MOTION, motion_only

HERE = Path(__file__).resolve().parent
OUT = HERE/"component_audit"
BLOCK = 5
BLOCKS = 4
AXES = (1,3,4,5)


def blocks(x):
    n,c,t,h,w = x.shape
    assert t==BLOCK*BLOCKS
    return x.reshape(n,c,BLOCKS,BLOCK,h,w)


def center(x):
    return x-x.mean(3,keepdim=True)


def direction(d):
    d = center(blocks(d))
    energy = d.square().mean(AXES,keepdim=True)
    return d/energy.clamp_min(1e-20).sqrt()


def project(v,unit):
    centered = center(blocks(v))
    p = centered-(centered*unit).mean(AXES,keepdim=True)*unit
    return p.reshape_as(v)


@torch.inference_mode()
def endpoints(rows,fields,anchor,folder):
    targets = {}
    for name in ENDPOINTS:
        pack,key = features(name,fields,rows,anchor)
        model = load_source_model(folder/name,pack.shared.shape[1],STEP)
        targets[name] = predict(model,pack,key).cpu()
    return targets[HISTORY],targets[ENDPOINTS[1]]


def assemble():
    _,meta,data,held,anchor,scale,identity = banks()
    archive = trusted(FOLDED,"folds.csv.gz")
    roster = pd.read_csv(FOLDED/"folds.csv.gz")
    assert meta.input_sha256.tolist()==roster.input_sha256.tolist()
    assert meta.target_sha256.tolist()==roster.target_sha256.tolist()
    assert roster.groupby("file").fold.nunique().eq(1).all()
    predicted = [torch.empty_like(data["x"]),torch.empty_like(data["x"])]
    group_ids = {}
    for j in range(FOLDS):
        idx = np.flatnonzero(roster.fold.eq(j))
        folder = FOLDED/str(j)
        group_ids[j] = {name:digest(folder/name/"receipt.json") for name in ENDPOINTS}
        points = endpoints(meta.iloc[idx],{k:v[idx] for k,v in data.items()},anchor,folder)
        for target,r in zip(predicted,points):
            target[idx] = r
    fixed = FULL/str(SEED)
    base = trusted(RELIABILITY,"signed.pt")["source_constant"]
    known = [(rows,field,endpoints(rows,field,anchor,fixed)) for rows,field in held]
    stamp = dict(data=identity,oof=digest(FOLDED/"receipt.json"),folds=group_ids,fold_hash=archive["products"]["folds.csv.gz"],
                 deployment={name:digest(fixed/name/"receipt.json") for name in ENDPOINTS},blend=base,
                 blend_source=digest(RELIABILITY/"receipt.json"))
    return (meta.assign(field_fold=roster.fold.to_numpy()),data,predicted),known,base,scale,stamp


def mixture(h,n,alpha):
    return h+alpha*(n-h)


def temporal_smooth_delta(x):
    p = F.pad(x,(0,0,0,0,1,1),mode="replicate")
    return .25*(p[:,:,:-2]+p[:,:,2:]-2*x)


@torch.inference_mode()
def audit_rows(meta,data,points,alpha):
    y,h,n = data["y"].cuda(),points[0].cuda(),points[1].cuda()
    base = mixture(h,n,alpha)
    e = y-base
    unit = direction(n-h)
    goal = project(e,unit)
    smooth = project(temporal_smooth_delta(base),unit)
    assert torch.allclose(blocks(goal).mean(3),torch.zeros_like(blocks(goal).mean(3)),atol=2e-6)
    assert (blocks(goal)*unit).mean(AXES).abs().max()<2e-6
    spatial = (1,2,3,4)
    r = e.square().mean(spatial)
    mean = blocks(e).mean(3).square().mean((1,2,3,4))
    ortho = goal.square().mean(spatial)
    aligned = (center(blocks(e))*unit).mean(AXES).square().mean(1)
    torch.testing.assert_close(mean+aligned+ortho,r,rtol=3e-5,atol=1e-8)
    fields = dict(mse=r,block_mean=mean,parallel=aligned,orthogonal=ortho,
                  smooth_energy=smooth.square().mean(spatial),smooth_dot=(e*smooth).mean(spatial))
    columns = ["domain","file","panel","phase","role","member","origin","rate","input_sha256"]
    if "field_fold" in meta:
        columns.append("field_fold")
    return meta[columns].assign(**{k:v.cpu().numpy() for k,v in fields.items()})


def smooth_fit(meta):
    files = meta.groupby(["domain","file"])[["smooth_dot","smooth_energy"]].mean()
    values = files.groupby(level=0).mean().mean()
    return float(np.clip(values.smooth_dot/max(values.smooth_energy,1e-20),-1,1))


def audit():
    OUT.mkdir(exist_ok=True)
    train,held,alpha,_,identity = assemble()
    fit = audit_rows(*train,alpha)
    dev = pd.concat([audit_rows(*block,alpha) for block in held],ignore_index=True)
    coefficients = {}
    for k,g in fit.groupby("field_fold"):
        coefficients[int(k)] = smooth_fit(fit[fit.field_fold.ne(k)])
    a = fit.field_fold.map(coefficients)
    c = smooth_fit(fit)
    groups = pd.concat((fit.assign(smoothing=a),dev.assign(smoothing=c)),ignore_index=True)
    groups = groups.assign(smooth_gain=lambda r:2*r.smoothing*r.smooth_dot-r.smoothing**2*r.smooth_energy)
    groups.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    names = ["phase","domain","panel"]
    cols = ["mse","block_mean","parallel","orthogonal","smooth_gain"]
    q = groups.groupby([*names,"file"])[cols].mean().groupby(level=names).mean()
    q = q.assign(orthogonal_share=q.orthogonal/q.mse,smoothing_gain_percent=100*q.smooth_gain/q.mse)
    q.reset_index().to_csv(OUT/"summary.csv",index=False)
    save(OUT,code=digest(Path(__file__)),data=identity,source_original_held_smoothing=coefficients,full_source_smoothing=c,
         target_energy_offline_only=True,new_native_denoises=0,new_confirmation_opened=0)
    print(q.round(6).to_string(),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    setup()
    audit()
