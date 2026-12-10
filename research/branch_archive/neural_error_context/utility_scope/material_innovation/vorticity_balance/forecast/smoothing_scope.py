"""Attribute the spatial control to forecast scales and test a matched history-only filter."""

import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from data import HERE, read
from fit_material import set_device
from kinematics_data import digest
from midpoint_controls import compare
from physical_metrics import rows
from screen import fit, legal_prediction
from transport_directions import features, group, known_terms, length, remove, unit

OUT = HERE / "smoothing_scope"


def laplace(q,dx,dy):
    center = q[...,1:-1,1:-1]
    val = torch.zeros_like(q)
    val[...,1:-1,1:-1] = (
        (q[...,1:-1,2:]+q[...,1:-1,:-2]-2*center)/dx**2
        +(q[...,2:,1:-1]+q[...,:-2,1:-1]-2*center)/dy**2)
    return val


def filters(x, center, tab, alternative=None):
    # This branch can be called without a native forecast whenever center is X-only.
    q,past = center.double(),x.double()
    dx,dy = float(tab.dx.iloc[0]),float(tab.dy.iloc[0])
    dt = q.new_tensor(tab["dt"].to_numpy())[:,None,None,None]
    span = [unit(group(q-past[:,:,-1:]))]
    changing = q-torch.cat((past[:,:,-4:],q[:,:,:-4]),dim=2)
    magnitude = length(group(changing))
    spatial = laplace(q,dx,dy)
    qvar = q.clone().requires_grad_(True)
    step = torch.cat((past[:,:,-1:],qvar),dim=2).diff(dim=2)
    time, = torch.autograd.grad(step,qvar,grad_outputs=step.detach())
    proposal = {"space":spatial,"space_wrong":spatial.roll((8,16),dims=(-2,-1)),"time":-time}
    if alternative is not None:
        proposal["native_space"] = laplace(alternative.double(),dx,dy)
    off = {name:remove(group(d),span) for name,d in proposal.items()}
    common = magnitude*torch.stack([length(v)>1e-10 for v in off.values()]).all(0)
    return {name:unit(d)*common for name,d in off.items()},features(past,sum(known_terms(past,dx,dy,dt)))


def scale_mse(q):
    a,b,c,d = (q[...,i::2,j::2] for i,j in ((0,0),(0,1),(1,0),(1,1)))
    res = ((a+b+c+d)*.5,(a-b+c-d)*.5,(a+b-c-d)*.5,(a-b-c+d)*.5)
    energy = torch.stack([z.square().mean((1,3,4))*.25 for z in res],dim=-1)
    assert (energy.sum(-1)-q.square().mean((1,3,4))).abs().max()<5e-8
    return energy


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    weights = {}
    old = HERE/"midpoint_controls/receipt.json"
    previous = json.loads(old.read_text())["weights"]
    leads,power = [],[]
    for role,bank,tab in read():
        x,y = (bank[k] for k in ("x","y"))
        issued = {}
        for anchor in ("midpoint","history_endpoint","native_endpoint"):
            center = bank[anchor]
            alt = bank["native"] if anchor=="midpoint" else None
            ds,feat = filters(x,center,tab,alt)
            if role=="fit":
                weights[anchor] = fit(tab,ds,feat,group((y-center).double()))
                continue
            issued[anchor] = center
            for name,z in ds.items():
                tuned = {r:f[name] for r,f in weights[anchor].items()}
                issued[f"{anchor}_{name}"] = legal_prediction(center,z,feat,tab.rate,tuned)
        if role=="fit":
            continue
        ds,cue,_ = compare({k:v for k,v in bank.items() if k!="y"},tab)
        key = "center_velocity_space_smooth"
        frozen = {int(r):torch.as_tensor(w[key],dtype=torch.float64,device="cuda") for r,w in previous.items()}
        issued["orthogonal_midpoint_space"] = legal_prediction(bank["midpoint"],ds[key],cue,tab.rate,frozen)
        rec = tab.to_dict("records")
        for arm,q in issued.items():
            leads.extend(rows(rec,arm,q,y,bank["midpoint"]))
            energy = scale_mse(q-y).cpu().tolist()
            for r, horizon in zip(rec,energy):
                for j,(a,b,c,d) in enumerate(horizon,1):
                    power.append(dict(r,arm=arm,lead=j,low=a,high_x=b,high_y=c,high_cross=d))
        print(role,"scored",len(issued),"forecast and filter outputs",flush=True)
    raw = pd.DataFrame(leads)
    assert len(raw)==len(power)==84*20*14
    assert raw.groupby(["panel","file","rate","origin","boundary","arm"]).lead.nunique().eq(20).all()
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False)
    bands = pd.DataFrame(power)
    bands.to_csv(OUT/"scale_leads.csv.gz",index=False)
    names = ["panel","rate","role","domain","file","arm"]
    f = raw.assign(first=raw.mse.where(raw.lead.eq(1)),last5=raw.mse.where(raw.lead.ge(16)))
    f = f.groupby(names)[["mse","first","last5","dynamic","fluct_corr","fluctuation","lag1","lag4"]].mean().reset_index()
    scale = bands.groupby(names)[["low","high_x","high_y","high_cross"]].mean().reset_index()
    scale.assign(high_total=scale[["high_x","high_y","high_cross"]].sum(axis=1)).to_csv(OUT/"file_scales.csv",index=False)
    comparisons = []
    for (panel,rate),part in f.groupby(["panel","rate"]):
        for a in ("orthogonal_midpoint_space","midpoint_space","history_endpoint_space","native_endpoint_space"):
            for b in sorted(set(part.arm)-{a}):
                selection = part[part.arm.isin((a,b))]
                for metric in ("mse","first","last5","dynamic","lag1","lag4"):
                    ans = paired(selection,metric,"arm",a,b)
                    comps = selection.groupby("arm")[metric].mean()
                    comparisons.append(dict(panel=panel,rate=rate,arm=a,reference=b,metric=metric,
                                            absolute=comps[a],ref_absolute=comps[b],**ans))
    pd.DataFrame(comparisons).to_csv(OUT/"paired.csv",index=False)
    stamp = dict(code=digest(Path(__file__)),source=digest(old),archive=digest(HERE/"data_receipt.json"),
                 physical_leads=len(raw),scale_leads=len(bands),native_calls=0,new_coefficients_fit_only=True,
                 independent_confirmation_opened=0,
                 weights={a:{r:{n:x.tolist() for n,x in v.items()} for r,v in f.items()} for a,f in weights.items()})
    (OUT/"receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")


if __name__ == "__main__":
    main()
