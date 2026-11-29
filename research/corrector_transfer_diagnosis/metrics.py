"""Physical error, signed gain and trajectory-weighted observational summaries."""
from collections import defaultdict
from statistics import mean

import numpy as np
import torch

from research.corrector_anchored_history.diagnostics import fields, moments
from research.corrector_residual_optimization.fit import track_weights


AXES = {"window": (1,2,3,4), "lead": (1,3,4), "channel": (2,3,4), "lead_channel": (3,4)}


def grouped(rows,keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def average_tracks(rows,keys,values):
    per_track = []
    for identity,batch in grouped(rows,(*keys,"trajectory")).items():
        per_track.append(dict(zip((*keys,"trajectory"),identity),**{k:mean(r[k] for r in batch) for k in values}))
    return [dict(zip(keys,identity),tracks=len(batch),**{k:mean(r[k] for r in batch) for k in values})
            for identity,batch in grouped(per_track,keys).items()]


def reduction(reference, estimate, target, axes):
    difference = estimate-reference
    remaining = target-reference
    c,u = (term.mean(axes) for term in (difference*remaining,difference.square()))
    m,b = (term.square().mean(axes) for term in (target-estimate,remaining))
    g = 2*c-u
    assert float((g-(b-m)).abs().max()) < 1e-15
    return c,u,g,b


def positions(axis):
    if axis=="window":
        return [{}]
    if axis=="lead":
        return [dict(lead=i) for i in range(1,21)]
    if axis=="channel":
        return [dict(channel=c) for c in ("u","v")]
    return [dict(channel=c,**{("mode" if axis=="mode" else "lead"):i}) for c in ("u","v") for i in range(1,21)]


@torch.inference_mode()
def measures(view,estimate,control,basis,std,split,arm,policy,axes=("window","lead","channel","lead_channel","mode")):
    result = []
    identity = [dict(split=split,arm=arm,policy=policy,trajectory=r["file"],re=r["re"],start=r["start"],
                     issue=r["start"]+20,physical_issue=r.get("physical_issue"),block=r.get("block","")) for r in view.data.cases]
    estimate,target = estimate.double(),view.target
    assert torch.isfinite(estimate).all()
    std = std.to(estimate)
    for axis in axes:
        dims = AXES.get(axis,(3,4))
        args = (view.current,control,estimate,target,view.s3)
        if axis=="mode":
            project = basis.to(target)
            args = tuple(None if x is None else (x.movedim(2,-1)@project).movedim(-1,2) for x in args)
        base,a0,guess,truth,s3 = args
        error = truth-guess
        values = [error.square().mean(dims),error.abs().mean(dims),(error/std).square().mean(dims),
                  truth.square().mean(dims),(truth-s3).square().mean(dims),*reduction(base,guess,truth,dims)]
        keys = ["mse","mae","normalized_mse","native_mse","s3_mse","C_B","U_B","G_B","B_mse"]
        if a0 is not None:
            values.extend(reduction(a0,guess,truth,dims))
            keys.extend(("C_H","U_H","G_H","A0_mse"))
        flat = torch.stack([v.reshape(len(identity),-1) for v in values],dim=-1).tolist()
        result.extend(dict(item,axis=axis,lead=place.get("lead"),channel=place.get("channel"),mode=place.get("mode"),
                           **{k:v for k,v in zip(keys,cell)}) for item,window in zip(identity,flat)
                      for place,cell in zip(positions(axis),window))
    return result


def means_with_optional(rows,keys):
    result = []
    for values,batch in grouped(rows,keys).items():
        columns = [key for key in ("mse","mae","normalized_mse","native_mse","s3_mse","C_B","U_B","G_B","B_mse",
                                   "C_H","U_H","G_H","A0_mse") if key in batch[0]]
        row, = average_tracks(batch,(),columns)
        for base in ("native_mse","s3_mse","B_mse","A0_mse"):
            value = row.get(base)
            row[base.replace("_mse","_pct")] = 100*(1-row["mse"]/value) if value else None
        result.append(dict(zip(keys,values),windows=len(batch),**row))
    return result


def paired(a,b):
    a,b = np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    assert len(a)==len(b)>0
    draws = np.random.default_rng(42).integers(len(a),size=(10000,len(a)))
    delta = b-a
    lo,hi = np.percentile(delta[draws].mean(1),(2.5,97.5))
    pct_lo,pct_hi = np.percentile(100*(1-a[draws].mean(1)/b[draws].mean(1)),(2.5,97.5))
    return dict(gain=float(delta.mean()),pct=float(100*(1-a.mean()/b.mean())),lower=float(lo),upper=float(hi),
                lower_pct=float(pct_lo),upper_pct=float(pct_hi),tracks=len(a),improved=int((delta>0).sum()))


@torch.inference_mode()
def observables(view):
    h = fields(view)
    energy = lambda x:x.double().square().mean((1,2,3,4))
    dot = lambda a,b:(a.double()*b.double()).mean((1,2,3,4))
    records = {f"{key}_rms":energy(value).sqrt() for key,value in h.items()}
    r,e0,e1 = (energy(h[k]) for k in ("R","E0","E1"))
    records.update(previous_s3=energy(view.historical),previous_i0=energy(view.past_i0),
                   previous_s3_gain=r-e0,previous_b_gain=r-e1,e0_over_r=e0/r.clamp_min(1e-30),
                   e1_over_r=e1/r.clamp_min(1e-30),current_native_d1=energy(view.data.p.diff(dim=2)),
                   current_s3=energy(view.s3),current_i0=energy(view.current-view.s3),
                   gradient=energy(view.data.x.diff(dim=3))+energy(view.data.x.diff(dim=4)))
    for k,v in h.items():
        records[f"{k}_d1"] = energy(v.diff(dim=2))
    for a,b in (("R","E0"),("R","E1"),("E0","E1")):
        records[f"cosine_{a}_{b}"] = dot(h[a],h[b])/(energy(h[a])*energy(h[b])).sqrt().clamp_min(1e-30)
    for i,c in enumerate(("u","v")):
        records[f"observed_{c}_rms"] = energy(view.data.x[:,i:i+1]).sqrt()
    values = torch.stack(list(records.values()),dim=1)
    assert torch.isfinite(values).all()
    return [dict(trajectory=r["file"],re=r["re"],start=r["start"],**dict(zip(records,features)))
            for r,features in zip(view.data.cases,values.tolist())]


def observable_thresholds(rows):
    counts = {k[0]:len(v) for k,v in grouped(rows,("trajectory",)).items()}
    weight = np.array([1/counts[r["trajectory"]]/len(counts) for r in rows])
    limits = {}
    for key in rows[0].keys()-{"trajectory","re","start"}:
        values = np.array([r[key] for r in rows])
        order = np.argsort(values,kind="stable")
        limits[key] = np.interp((1/3,2/3),np.cumsum(weight[order]),values[order]).tolist()
    return limits


def conditional_relations(view):
    rows = []
    target = view.target-view.current
    w = track_weights(view.data)
    weights = w[:,None,None]
    b = (target.square().mean((3,4))*weights).sum(0)
    for label,history in fields(view).items():
        cross,pearson = moments(history,target,w)
        a = (history.square().mean((3,4))*weights).sum(0)
        cosine = cross/(a[...,None]*b[:,None,:]).sqrt().clamp_min(1e-30)
        for c,channel in enumerate(("u","v")):
            for p in range(20):
                for q in range(20):
                    rows.append(dict(history=label,channel=channel,previous_lead=p+1,lead=q+1,lag=20+q-p,same=p==q,
                                     inner=float(cross[c,p,q]),pearson=float(pearson[c,p,q]),cosine=float(cosine[c,p,q])))
    return rows
