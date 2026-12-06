"""Separate the strongest balance readout from smoothing at the identical frozen forecast."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from data import HERE, read
from fit_material import METRICS, set_device
from kinematics_data import digest
from screen import SCORES, fit, score_panel
from transport_directions import components, features, group, known_terms, length, remove, scalar, unit

OUT = HERE / "midpoint_controls"
FOCAL = "center_transport"


def compare(bank, tab):
    x,mid,b = (bank[k].double() for k in ("x","midpoint","native"))
    dx,dy = float(tab.dx.iloc[0]),float(tab.dy.iloc[0])
    dt = x.new_tensor(tab["dt"].to_numpy())[:,None,None,None]
    obs = known_terms(x,dx,dy,dt)
    last = x[:,:,-1:]
    q = mid.clone().requires_grad_(True)
    t,a = components(q,last,dx,dy,dt)
    full = t+a
    st,sa = obs
    # Every source is fitted on the same data and projected in the same way.
    load = {
        "center_transport": (full, full-st-sa),
        "center_time": (full, t-st),
        "center_advection": (full, a-sa),
        "center_time_gradient": (t, t-st),
        "center_wrong_support": (full, full-(st+sa).roll((7,15),dims=(-2,-1))),
        "center_no_support": (full, full),
    }
    proposed = {}
    for name,(operator,driver) in load.items():
        g, = torch.autograd.grad(operator,q,grad_outputs=driver.detach(),retain_graph=True)
        proposed[name] = -g
    seq = torch.cat((last,q),dim=2)
    motion = seq.diff(dim=2)
    g, = torch.autograd.grad(motion,q,grad_outputs=motion.detach())
    proposed["center_velocity_time_smooth"] = -g
    d = mid
    smooth = torch.zeros_like(d)
    smooth[...,1:-1,1:-1] = (
        (d[...,1:-1,2:]+d[...,1:-1,:-2]-2*d[...,1:-1,1:-1])/dx**2
        +(d[...,2:,1:-1]+d[...,:-2,1:-1]-2*d[...,1:-1,1:-1])/dy**2
    )
    proposed["center_velocity_space_smooth"] = smooth

    pair = unit(group((bank["native_endpoint"]-bank["history_endpoint"]).double()))
    delta = remove(group(b-mid),[pair])
    span = [pair,unit(delta)]
    deltas = {name:remove(group(g),span) for name,g in proposed.items()}
    active = torch.stack([length(d)>1e-9 for d in deltas.values()]).all(0)
    radius = length(delta)*active
    directions = {name:unit(d)*radius for name,d in deltas.items()}
    err = max(float((length(z)-radius).abs().max()) for z in directions.values())
    orth = max(float((scalar(z,p).abs()/length(z).clamp_min(1e-8)).max()) for z in directions.values() for p in span)
    assert max(err,orth)<1e-7
    return directions,features(x,st+sa),dict(norm_discrepancy=err,axis_overlap=orth,active=float(active.double().mean()))


def report(table):
    names = ["panel","rate","role","domain","file","arm"]
    assert not table.duplicated([*names,"boundary","member","origin","lead"]).any()
    assert table.groupby([*names,"boundary","member","origin"]).lead.nunique().eq(20).all()
    table.to_csv(OUT/"physical_leads.csv.gz",index=False)
    fields = table.assign(first=table.mse.where(table.lead.eq(1)),
                          early5=table.mse.where(table.lead.le(5)),
                          late5=table.mse.where(table.lead.ge(16)))
    f = fields.groupby(names)[list(METRICS)].mean().reset_index()
    f.to_csv(OUT/"physical_files.csv",index=False)
    answers = []
    for (panel,rate),part in f.groupby(["panel","rate"]):
        for a in (FOCAL,"center_time_gradient","center_velocity_space_smooth","oracle_"+FOCAL):
            for b in sorted(set(part.arm)-{a}):
                data = part[part.arm.isin((a,b))]
                for m in SCORES:
                    res = paired(data,m,"arm",a,b)
                    w = data.groupby("arm")[m].mean()
                    answers.append(dict(panel=panel,rate=rate,arm=a,reference=b,metric=m,
                                        absolute=w[a],ref_absolute=w[b],**res))
    pd.DataFrame(answers).to_csv(OUT/"paired.csv",index=False)


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    parameters = None
    diag,results = {},[]
    for panel,bank,index in read():
        ds,feat,diag[panel] = compare({k:v for k,v in bank.items() if k!="y"},index)
        if parameters is None:
            parameters = fit(index,ds,feat,group((bank["y"]-bank["midpoint"]).double()))
        else:
            results.append(score_panel(bank,index,ds,feat,parameters))
        print(panel,"identical anchor, all controls verified",flush=True)
    frame = pd.concat(results,ignore_index=True)
    report(frame)
    stamp = dict(code=digest(Path(__file__)),solver=digest(HERE/"screen.py"),geometry=digest(HERE/"transport_directions.py"),
                 data=digest(HERE/"data_receipt.json"),physical_leads=len(frame),panels=diag,
                 weights={r:{k:v.tolist() for k,v in w.items()} for r,w in parameters.items()},
                 new_native_calls=0,independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")


if __name__ == "__main__":
    main()
