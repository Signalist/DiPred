"""Fit matched signed directional probes and evaluate complete velocity forecasts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from data import HERE, PANELS, read
from transport_directions import ARMS, FOCAL, build, derivative_check, group, scalar, ungroup
from fit_material import METRICS, REFERENCES, set_device
from kinematics_data import digest
from physical_metrics import rows

OUT = HERE / "results"
RIDGE_FRACTION = .035
LABELS = dict(native="Native DiPred", simple_refit="SimpleRes", midpoint="Fixed midpoint",
              native_balance="Transport balance", time_only="Time-only cue",
              native_motion="Native four-frame change", time_mismatch="Time-mismatched balance",
              space_mismatch="Space-mismatched balance")
SCORES = ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")


def fit(table, ds, cue, e):
    design = {a:v.unsqueeze(-1)*cue.unsqueeze(-2) for a,v in ds.items()}
    weights = {}
    for rate, tab in table.groupby("rate"):
        models = {}
        for arm,d in design.items():
            gram,num = [],[]
            for _,part in tab.groupby("file"):
                i = part.index.to_numpy()
                design_file = d[i].transpose(0,1).flatten(1,-2)
                resid = e[i].transpose(0,1).flatten(1).unsqueeze(-1)
                count = design_file.size(1)
                gram.append(design_file.transpose(1,2)@design_file/count)
                num.append(design_file.transpose(1,2)@resid/count)
            g,h = torch.stack(gram).mean(0),torch.stack(num).mean(0)
            diag = RIDGE_FRACTION*torch.diag_embed(g.diagonal(dim1=-2,dim2=-1).clamp_min(1e-20))
            models[arm] = torch.linalg.solve(g+diag,h).squeeze(-1)
        weights[int(rate)] = models
    # N, segment, patch, channel -> amplitude map, with exactly three coefficients per segment.
    assert all(v.shape==(e.size(1),3) and v.isfinite().all() for f in weights.values() for v in f.values())
    return weights


def legal_prediction(mid, direction, feature, rate, weights):
    per_rate = torch.stack([weights[int(r)] for r in rate])
    scalar_field = (feature * per_rate[:,:,None,None,:]).sum(-1,keepdim=True)
    return mid + ungroup(direction*scalar_field,mid.shape).float()


def score_panel(bank, table, ds, cue, train):
    y,mid = bank["y"],bank["midpoint"]
    scores = table.to_dict("records")
    reference = {k:bank[k] for k in (*REFERENCES,"history_endpoint","native_endpoint","midpoint")}
    out = []
    e = group((y-mid).double())
    for arm,d in ds.items():
        parameters = {r:v[arm] for r,v in train.items()}
        predicted = legal_prediction(mid,d,cue,table.rate.tolist(),parameters)
        reference[arm] = predicted
        gain = (scalar(d,e)/scalar(d,d).clamp_min(1e-18))
        reference[f"oracle_{arm}"] = mid + ungroup(d*gain,mid.shape).float()
    for name,value in reference.items():
        out.extend(rows(scores,name,value,y,mid))
    return pd.DataFrame.from_records(out)


def shared_operator(bank, table):
    # Give both cadences the same 10 observed and 10 verification times.
    samples = {}
    fast = table.rate.eq(1).to_numpy()
    for k,v in bank.items():
        x = v[fast,:,1::2]
        y = v[~fast,:,-10:] if k=="x" else v[~fast,:,:10]
        dst = v.new_empty((len(v),2,10,32,64))
        dst[fast],dst[~fast] = x,y
        samples[k] = dst
    shared = table.assign(dt=0.04)
    clock = ["file","boundary","member"]
    a = shared.loc[fast].sort_values(clock).index.to_numpy()
    b = shared.loc[~fast].sort_values(clock).index.to_numpy()
    assert np.array_equal(shared.loc[a,clock],shared.loc[b,clock])
    assert torch.equal(samples["x"][a],samples["x"][b])
    assert torch.equal(samples["y"][a],samples["y"][b])
    return samples,shared


def summarize(raw,where,full):
    raw.to_csv(where/"physical_leads.csv.gz",index=False)
    names = ["panel","role","domain","file","rate","arm"]
    identity = [*names,"origin","boundary","member"]
    assert not raw.duplicated([*identity,"lead"]).any()
    assert raw.groupby(identity).lead.nunique().eq(20 if full else 10).all()
    frames = raw.assign(first=raw.mse.where(raw.lead.eq(1)),
                        early5=raw.mse.where(raw.lead.le(5)),
                        late5=raw.mse.where(raw.lead.ge(16 if full else 6)))
    f = frames.groupby(names)[list(METRICS)].mean().reset_index()
    f.to_csv(where/"physical_files.csv",index=False)
    if full:
        clock = frames[(frames.rate.eq(1)&frames.lead.mod(2).eq(0))|
                       (frames.rate.eq(2)&frames.lead.le(10))].copy()
        clock["common_lead"] = np.where(clock.rate.eq(1),clock.lead//2,clock.lead)
    else:
        clock = frames.assign(common_lead=frames.lead)
    clock.to_csv(where/"common_clock_leads.csv.gz",index=False)
    result = []
    for data,key,metrics in ((f,"whole",SCORES),(clock,"common_clock",("mse",))):
        for (panel,rate),p in data.groupby(["panel","rate"]):
            for arm in (FOCAL,"time_only","midpoint_balance","oracle_"+FOCAL):
                for ref in sorted(set(p.arm)-{arm}):
                    g = p[p.arm.isin((arm,ref))]
                    for m in metrics:
                        est = paired(g,m,"arm",arm,ref)
                        avg = g.groupby(["file","arm"])[m].mean().groupby(level="arm").mean()
                        result.append(dict(panel=panel,scope=key,rate=rate,arm=arm,reference=ref,
                                           metric=m,absolute=avg[arm],ref_absolute=avg[ref],**est))
    pd.DataFrame(result).to_csv(where/"paired.csv",index=False)
    c = frames.groupby([*names,"lead"]).mse.mean().groupby(level=["panel","rate","arm","lead"]).mean().reset_index()
    c.to_csv(where/"curves.csv",index=False)
    if full:
        for (panel,rate),d in c.groupby(["panel","rate"]):
            pivot = d.pivot(index="lead",columns="arm",values="mse")
            assert list(pivot.index)==list(range(1,21))
            render(pivot,LABELS,where/f"{panel}_rate{rate}")
    return len(clock)


def run(mode):
    root = OUT/mode
    root.mkdir(exist_ok=True,parents=True)
    train = None
    parts,checks = [],{}
    for role,bank,table in read():
        if mode=="shared_stencil":
            bank,table = shared_operator(bank,table)
        features = {k:v for k,v in bank.items() if k!="y"}
        ds,cue,proof = build(features,table)
        checks[role] = dict(proof,adjoint=derivative_check(features,table))
        if role==PANELS[0]:
            truth = group((bank["y"]-bank["midpoint"]).double())
            train = fit(table,ds,cue,truth)
        else:
            assert train is not None
            parts.append(score_panel(bank,table,ds,cue,train))
        print(mode,role,"verified",flush=True)
    data = pd.concat(parts,ignore_index=True)
    common = summarize(data,root,mode=="full")
    stamp = dict(code=digest(Path(__file__)),directions=digest(HERE/"transport_directions.py"),data=digest(HERE/"data_receipt.json"),
                 target_leads=20 if mode=="full" else 10,weights={r:{k:v.tolist() for k,v in f.items()} for r,f in train.items()},
                 regularization=RIDGE_FRACTION,checks=checks,raw_leads=len(data),common_leads=common,
                 native_calls=0,independent_confirmation_opened=0)
    (root/"receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")


if __name__=="__main__":
    set_device()
    for name in ("full","shared_stencil"):
        run(name)
