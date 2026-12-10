"""Localize failure using true future balance and linearized defects as offline diagnostics."""

import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from data import HERE, read
from fit_material import set_device
from kinematics_data import digest
from physical_metrics import rows
from transport_directions import components, group, known_terms, length, remove, scalar, ungroup, unit

OUT = HERE / "bridge"
ARMS = ("visible_background","truth_background","linearized_true_velocity")


def transport(field, last, scales):
    return sum(components(field,last,*scales))


def diagnostics(bank, index):
    x,b,y,mid = (bank[k].double() for k in ("x","native","y","midpoint"))
    last = x[:,:,-1:]
    scales = (float(index.dx.iloc[0]),float(index.dy.iloc[0]),
              b.new_tensor(index["dt"].to_numpy())[:,None,None,None])
    pair = unit(group((bank["native_endpoint"]-bank["history_endpoint"]).double()))
    removed = unit(remove(group(b-mid),[pair]))
    span = [pair,removed]
    err = group(y-mid)
    identifiable = ungroup(remove(err,span),y.shape)
    # The transport operator is at most quadratic in velocity. Its symmetric difference
    # at half the perturbation is its exact directional derivative.
    perturb = -.5*identifiable
    linear = transport(b+perturb,last,scales)-transport(b-perturb,last,scales)
    visible = transport(b,last,scales)-sum(known_terms(x,*scales))
    # B-midpoint is already known. Anchor the diagnostic truth gap to the evaluated midpoint.
    held_out = transport(mid,last,scales)-transport(y,last,scales)
    sources = dict(zip(ARMS,(visible,held_out,linear)))
    q = b.clone().requires_grad_(True)
    t = transport(q,last,scales)
    forecasts,notes = {},[]
    for i,name in enumerate(ARMS):
        driver = sources[name].detach()
        gradient, = torch.autograd.grad(t,q,grad_outputs=driver,retain_graph=i<len(ARMS)-1)
        u = unit(remove(group(-gradient),span))
        dot = scalar(u,err)
        d = ungroup(u*dot, y.shape)
        forecasts[name] = mid + d
        normalizer = length(err).clamp_min(1e-12)
        cosine = dot / normalizer
        cos_power = (cosine.square()*normalizer.square()).flatten(1).sum(1)/normalizer.square().flatten(1).sum(1)
        globaldot = dot.flatten(1).sum(1)/normalizer.flatten(1).sum(1)
        source_norm = driver.square().mean((1,2,3)).sqrt()
        src_linear = sources[ARMS[-1]]
        agreement = (driver*src_linear).mean((1,2,3))/(source_norm*src_linear.square().mean((1,2,3)).sqrt()).clamp_min(1e-12)
        if name == ARMS[-1]:
            lhs = (-gradient*identifiable).flatten(1).sum(1)
            rhs = driver.square().flatten(1).sum(1)
            assert ((lhs-rhs).abs()/rhs.clamp_min(1e-8)).max() < 1e-10
        p = torch.stack((cos_power,globaldot,source_norm,agreement),1).cpu().tolist()
        notes.extend(dict(meta,arm=name,projected_fraction=a,signed_alignment=b,defect_norm=c,defect_cosine_linear=d)
                     for meta,(a,b,c,d) in zip(index.to_dict("records"),p))
    return forecasts,notes


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    leads, info = [], []
    for role,bank,idx in read():
        if role=="fit":
            continue
        meta = idx.to_dict("records")
        center = bank["midpoint"]
        y = bank["y"]
        ref, note = diagnostics(bank,idx)
        info.extend(note)
        ref["midpoint"] = center
        for arm,p in ref.items():
            leads.extend(rows(meta, arm, p.float(), y, center))
        print(role,"offline diagnostic",len(idx),"previously used windows",flush=True)
    raw = pd.DataFrame(leads)
    assert len(raw)==84*20*4 and raw.groupby(["panel","file","origin","boundary","rate","arm"]).lead.nunique().eq(20).all()
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False)
    pd.DataFrame(info).to_csv(OUT/"directions.csv",index=False)
    r = raw.assign(first=raw.mse.where(raw.lead.eq(1)),late5=raw.mse.where(raw.lead.ge(16)))
    table = []
    for (panel,rate),d in r.groupby(["panel","rate"]):
        for key in ARMS:
            for reference in ("midpoint","visible_background"):
                if key==reference:
                    continue
                for metric in ("mse","first","late5","dynamic","lag1","lag4"):
                    ans = paired(d[d.arm.isin((key,reference))],metric,"arm",key,reference)
                    table.append(dict(panel=panel,rate=rate,arm=key,reference=reference,metric=metric,**ans))
    pd.DataFrame(table).to_csv(OUT/"paired.csv",index=False)
    stamp = dict(code=digest(Path(__file__)),directions=digest(HERE/"transport_directions.py"),
                 data=digest(HERE/"data_receipt.json"),physical_leads=len(raw),original_files=15,
                 true_future_used_for_offline_diagnostics=True,native_calls=0,independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")


if __name__ == "__main__":
    main()
