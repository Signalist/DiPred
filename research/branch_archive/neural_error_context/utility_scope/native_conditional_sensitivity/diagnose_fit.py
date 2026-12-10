"""Separate in-source fit, held alignment, and the learned action's scale limit."""

from native_jvp import RESPONSES, centered, rms

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cache_sensitivity import HERE, roster
from context_data import CASE
from dynamic_corrector import RECEIVER_PATH, package
from fit_dynamic import setup
from fit_free_response import OUT as FREE, features, predict
from fit_local_response import make_window, representation, restore
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from local_geometry import assemble
from score_sensitivity import match

OUT = HERE/"diagnosis"
LOCAL = HERE/"learned_full_42_480"


def vector_stats(rows,d,error,arm,model):
    e = centered(error)
    ax = (1,2,3,4)
    dot = (d*e).mean(ax)
    power = d.square().mean(ax)
    dyn = e.square().mean(ax)
    mse = error.square().mean(ax)
    forward = (2*dot-power)
    # Retrospective rescaling of the already emitted correction.
    ray = dot.clamp_min(0).square()/power.clamp_min(1e-24)
    line = dot.square()/power.clamp_min(1e-24)
    values = dict(receiver=mse,base_dynamic=dyn,twice_alignment=2*dot,energy=power,gain=forward,
                  offline_ray_given_learned_action=ray,offline_line_given_learned_action=line)
    return rows[CASE].assign(arm=arm,model=model,**{k:v.cpu().numpy() for k,v in values.items()})


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    full = HERE/"full"
    trusted(full,"response.pt")
    cache = torch.load(full/"response.pt",map_location="cpu",weights_only=True)
    groups,fixed,_ = roster("full")
    records,similarity = [],[]
    cursor = 0
    for rows,values in groups:
        sl = slice(cursor,cursor+len(rows))
        cursor += len(rows)
        w = make_window(rows,values,fixed)
        p = package(rows,{k:v for k,v in values.items() if k!="y"},fixed["anchor"])
        assert torch.equal(p.base,w.base)
        error = w.target-w.base
        x,y = (centered(cache[k][sl]) for k in ("signed","first_stage"))
        dx,dy = rms(x),rms(y)
        cosine = (x*y).mean((1,2,3,4),keepdim=True)/(dx*dy).clamp_min(1e-16)
        similarity.append(rows[CASE].assign(full_first_cos=cosine.flatten().numpy(),
                          full_rms=dx.flatten().numpy(),first_rms=dy.flatten().numpy()))
        for arm in RESPONSES:
            d = match({"signed":cache["signed"][sl],arm:cache[arm][sl]})[arm].cuda().float()
            xlocal = representation(w,d)
            model = restore(LOCAL/arm/"step480.pt")
            act = assemble(d,model(xlocal))
            records.append(vector_stats(rows,act,error,arm,"tile_coefficients"))
            xf = features(p,d)
            point = predict(FREE/arm,240,xf,p).cuda()
            records.append(vector_stats(rows,point-p.base,error,arm,"free_vector"))
    raw = pd.concat(records,ignore_index=True)
    metrics = ["receiver","base_dynamic","twice_alignment","energy","gain",
                 "offline_ray_given_learned_action","offline_line_given_learned_action"]
    assert np.isfinite(raw[metrics].to_numpy()).all()
    raw.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    groups = ["phase","domain","panel","rate","model","arm","file"]
    per_file = raw.groupby(groups)[metrics].mean()
    report = per_file.groupby(level=groups[:-1]).mean()
    normalized = report.div(report.receiver,axis=0)*100
    normalized.to_csv(OUT/"normalized.csv")
    pd.concat(similarity,ignore_index=True).to_csv(OUT/"stage_overlap.csv",index=False)
    save(OUT,code=digest(Path(__file__)),full=digest(full/"receipt.json"),
         local=digest(LOCAL/"receipt.json"),free=digest(FREE/"receipt.json"),receiver=digest(RECEIVER_PATH/"receipt.json"),
         no_held_selection=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    run()
