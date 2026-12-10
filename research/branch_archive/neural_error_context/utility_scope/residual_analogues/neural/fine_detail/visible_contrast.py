"""File-held tests of whether a fine-grid contrast is visible to coarse forecasts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from band_basis import bands, join
from fit_material import METRICS, set_device
from kinematics_data import digest
from measured_overlap import IDENT
from physical_metrics import rows
from revision_data import load_roles
from revision_refs import compare_simple
from sampling_check import H, W, reconstructions

HERE = Path(__file__).resolve().parent
OUT = HERE / "visibility"
BASE = "simple_refit"
ARMS = ("native_query", "history_query", "spatially_mismatched")
LABELS = ("contrast", "official_residual")
RIDGE = .04


def temporal(field, initial):
    return field-torch.cat((initial,field[:, :, :-1]),dim=2)


def features(visible, arm):
    x,p,o = (visible[v] for v in ("x",BASE,"ordinary_logit"))
    anchor = .5*(p+o)
    valid = visible["empirical" if arm=="history_query" else "native"]
    q = valid-anchor
    d = temporal(valid,x[:, :, -1:])-temporal(anchor,x[:, :, -1:])
    if arm=="spatially_mismatched":
        q,d = (v.roll((8,16),dims=(-2,-1)) for v in (q,d))
    reference = x[:, :, -1:].expand_as(anchor)
    activity = (x[:, :, -1:]-x[:, :, -5:-4]).expand_as(anchor)
    inputs = (reference,anchor,temporal(anchor,x[:, :, -1:]),p-o,q,d,activity,
              x[:, :, -6:].mean(2,keepdim=True).expand_as(anchor))
    tensor = torch.cat([bands(v[:, :, :, H,W])[0] for v in inputs],dim=1)
    return tensor.permute(0,2,3,4,1).contiguous()


def normals(x,target):
    f=x.flatten(0,-2).double()
    y=target.permute(0,2,3,4,1).reshape(-1,6).double()
    return f.T@f,f.T@y


def solve(a,b):
    value = torch.linalg.solve(a+RIDGE*a.diag().clamp_min(1e-14).diag(),b)
    assert value.isfinite().all()
    return value.float()


def output(x,w):
    return (x@w).permute(0,4,1,2,3).contiguous()


def calibration(x,a,e,fold):
    normal={i:normals(x[fold==i],a[fold==i]) for i in range(4)}
    both = torch.zeros_like(a)
    for i in range(4):
        g,h = (sum(v) for v in zip(*(normal[j] for j in range(4) if j!=i)))
        both[fold==i] = output(x[fold==i],solve(g,h))
    slope = (both*e).sum((0,2,3,4))/both.square().sum((0,2,3,4)).clamp_min(1e-12)
    return slope.clamp(0,2)


def embed(contrast,template):
    parts=[torch.zeros_like(v) for v in bands(template[:, :, :, H,W])]
    parts[0]=contrast
    result=torch.zeros_like(template)
    result[:, :, :, H,W]=join(parts)
    return result


def write_scores(predictors, indices, official, targets):
    whole, meta = official, indices.to_dict("records")
    y, base = whole["y"], whole[BASE]
    ordinary=whole["ordinary_logit"]
    midpoint=.5*(base+ordinary)
    forecasts={k:whole[k] for k in (BASE,"native","ordinary_logit","strong_direct","linear","strong_state_history")}
    forecasts["midpoint"]=midpoint
    raw_contrasts=[]
    raw=[]
    for arm,label,estimate in predictors:
        truth=targets[label]
        e=estimate-truth
        n=truth[0,:,0].numel()
        for lead in range(truth.shape[2]):
            a,b=(v[:,:,lead] for v in (truth,estimate))
            errors=torch.stack((e[:,:,lead].square().flatten(1).mean(1),a.square().flatten(1).mean(1),
                                b.square().flatten(1).mean(1),(a*b).flatten(1).mean(1)),dim=-1).cpu().numpy()
            components=pd.DataFrame(errors,columns=("mse","target_energy","prediction_energy","dot"))
            raw_contrasts.append(pd.concat((indices.reset_index(drop=True),components),axis=1).assign(arm=arm,label=label,lead=lead+1,coefficient_count=n))
        forecasts[arm]=midpoint+embed(estimate,base)
    for arm,f in forecasts.items():
        raw.extend(rows(meta,arm,f,y,base))
    a=pd.concat(raw_contrasts,ignore_index=True)
    g=pd.DataFrame(raw)
    a.to_csv(OUT/"target_leads.csv.gz",index=False)
    assert g.groupby([*IDENT,"arm"]).lead.nunique().eq(20).all()
    g.to_csv(OUT/"physical_leads.csv.gz",index=False)
    m=g.assign(first=g.mse.where(g.lead.eq(1)),early5=g.mse.where(g.lead.le(5)),late5=g.mse.where(g.lead.ge(16)))
    coords=["role","domain","file","rate","arm"]
    f=m.groupby(coords)[list(METRICS)].mean().reset_index()
    f.to_csv(OUT/"physical_files.csv",index=False)
    keys=[*coords,"label"]
    metric=["mse","target_energy","prediction_energy","dot"]
    summary=a.groupby(keys)[metric].mean().groupby(level=["arm","label"]).mean().reset_index()
    summary["cosine"]=summary["dot"]/(summary.target_energy*summary.prediction_energy)**.5
    summary["mse_gain_percent"]=100*(1-summary.mse/summary.target_energy)
    summary.to_csv(OUT/"target_summary.csv",index=False)
    estimates=[]
    for arm,_,_ in predictors:
        for ref in (BASE,"midpoint","ordinary_logit","strong_direct"):
            for k in METRICS[:8]:
                estimate=paired(f[f.arm.isin((arm,ref))],k,"arm",arm,ref)
                estimates.append(dict(arm=arm,reference=ref,metric=k,**estimate))
    pd.DataFrame(estimates).to_csv(OUT/"physical_pairs.csv",index=False)
    traces=g.groupby([*coords,"lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack(0)
    assert list(traces.index)==list(range(1,21))
    render(traces,dict(native="Native DiPred",simple_refit="SimpleRes",ordinary_logit="Ordinary",midpoint="Fixed 50/50",
                       native_query_calibrated="Contrast estimate",native_query_direct="Direct fine-detail readout"),OUT/"official")
    return len(g),len(a)


@torch.inference_mode()
def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    fields=("x","y","native",BASE,"ordinary_logit","empirical","strong_direct","strong_state_history","linear")
    data,index,archive=load_roles(("fit","source_selection"),fields)
    compare_simple(data)
    known={p:v for p,v in data.items() if p!="y"}
    target=data["y"][:, :, :, H,W]
    refs,used=reconstructions(index,data["y"])
    c=.5*(data[BASE]+data["ordinary_logit"])
    actual={"contrast":bands(target-refs["curvature_cancelled"])[0],
            "official_residual":bands(target-c[:, :, :, H,W])[0]}
    fit=index.role.eq("fit").to_numpy()
    hold=~fit
    a,b=set(index.loc[fit,"file"]),set(index.loc[hold,"file"])
    assert len(a)==31 and len(b)==15 and a.isdisjoint(b)
    assert index.groupby(["file","role"]).size().eq(3).all()
    order=sorted(a,key=lambda v:hashlib.sha256(("visible-fine-fold:"+v).encode()).digest())
    assign={name:i%4 for i,name in enumerate(order)}
    fold=index.loc[fit,"file"].map(assign).to_numpy()
    readings,predictions={},[]
    for arm in ARMS:
        x=features(known,arm)
        for label,y in actual.items():
            w=solve(*normals(x[fit],y[fit]))
            append=output(x[hold],w)
            readings[f"{arm}_{label}"]=w.tolist()
            if label=="contrast":
                gain=calibration(x[fit],y[fit],actual["official_residual"][fit],fold)
                readings[f"{arm}_gain"]=gain.tolist()
                predictions.append((f"{arm}_raw",label,append))
                predictions.append((f"{arm}_calibrated","official_residual",append*gain.reshape(1,6,1,1,1)))
            else:
                predictions.append((f"{arm}_direct",label,append))
    counts=write_scores(predictions,index.loc[hold,list(IDENT)],{k:v[hold] for k,v in data.items()}, {k:v[hold] for k,v in actual.items()})
    receipt=dict(code=digest(HERE/"visible_contrast.py"),target_code=digest(Path(reconstructions.__code__.co_filename)),
                 archive=archive,fit_files=len(a),held_files=len(b),raw_target_frames=sum(u["exact_target_frames"] for u in used),
                 official_physical_leads=counts[0],target_leads=counts[1],fold_assignment=assign,weights=readings,
                 native_calls=0,independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Verified original-grid visibility and", counts[0], "official held lead errors",flush=True)


if __name__=="__main__":
    main()
