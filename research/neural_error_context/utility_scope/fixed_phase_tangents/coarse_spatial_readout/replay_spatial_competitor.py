"""Replay the established spatial competitor on exact trained rank-six development windows."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from fit_phase import GZIP, save, trusted
from innovation_assay import exact_pairs, long_rows, measures
from innovation_packets import NUM, numeric_inputs, numeric_targets
from local_ceiling import read_bank
from native_after_history import OUT as OLD
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
FORECAST=NUM/"forecast"
OUT=HERE/"replay"
sys.path.insert(0,str(FORECAST))
from smoothing_scope import filters, scale_mse
from screen import legal_prediction
sys.path.pop(0)

SEED=42
KEYS=("space","space_wrong","time")


@torch.no_grad()
def fitless_actions(x,anchor,table,stamp):
    # The archived temporal direction uses a derivative of the issued field.
    with torch.enable_grad():
        directions,features=filters(x,anchor,table)
    return {k:legal_prediction(anchor,directions[k],features,table.rate,
                               {int(i):torch.as_tensor(q[k],device=x.device,dtype=torch.float64)
                                for i,q in stamp["weights"]["midpoint"].items()}).detach()
            for k in KEYS}


def analyze(p):
    rows=[]
    all_=[("full",p),*((f"rate{k}",a) for k,a in p.groupby("rate"))]
    all_.extend((f"matched{k}",a) for k,a in shared_clock(p).groupby("rate"))
    fields=("mse","dynamic","mean_field","lag1","lag4","low","high")
    pairs=[*(("strong_"+a,"frozen") for a in KEYS),*(("weak_"+a,"midpoint") for a in KEYS),
           ("strong_add_midpoint_space","frozen"),("strong_space","strong_space_wrong"),
           ("strong_space","strong_time"),("strong_space","weak_space")]
    for scope,q in all_:
        active=("mse","low","high") if scope.startswith("matched") else fields
        f=files(q,["arm"],active)
        for m in active:
            v=f[m].unstack("arm")
            for a,b in pairs:
                rows.append(dict(lead_set=scope,arm=a,reference=b,metric=m,**boot(v[[a,b]],gain)))
    return pd.DataFrame(rows)


def run():
    from fit_dynamic import setup
    setup()
    torch.set_num_threads(4)
    raw,m,src=numeric_inputs()
    labels,y_id=numeric_targets()
    assert pd.DataFrame(labels["rows"])[["file","origin","rate"]].equals(m[["file","origin","rate"]])
    y=labels["y"].cuda()
    exact_pairs(m,raw["x"],y,26)
    known=NUM/"calibrated_transfer"/"freeze.json"
    reg=json.loads(known.read_text())
    fixture=FORECAST/"smoothing_scope"/"receipt.json"
    coeff=json.loads(fixture.read_text())
    assert coeff["code"]==filestamp(FORECAST/"smoothing_scope.py")
    assert reg["previous_cylinder_windows_sha256"]==filestamp(FORECAST/"windows.csv")
    earlier=pd.read_csv(FORECAST/"windows.csv")
    assert not set(m.file)&set(earlier.file)
    dx,dy=reg["projected_dx"],reg["projected_dy"]
    assert all(np.isclose(4*r["coordinate_audit"]["raw_dx"],dx) and
               np.isclose(4*r["coordinate_audit"]["raw_dy"],dy) for r in reg["source_data"])
    table=m[["file","group","rate","origin","boundary"]].copy().assign(dt=.02*m.rate,dx=dx,dy=dy)
    source=raw["predictions"]
    mid=source["spatial_midpoint"].cuda()
    x=raw["x"].cuda()
    h=read_bank(OLD,"numeric")[str(SEED)]["point"]["frozen"].cuda()
    a=fitless_actions(x,h,table,coeff)
    b=fitless_actions(x,mid,table,coeff)
    data={"frozen":h,"midpoint":mid,"strong_add_midpoint_space":h+(b["space"]-mid),
          **{"strong_"+k:v for k,v in a.items()},**{"weak_"+k:v for k,v in b.items()}}
    panel=[]
    mask=torch.ones_like(y[:,:1])
    for arm,point in data.items():
        ref=h if arm=="frozen" or arm.startswith("strong") else mid
        energy=scale_mse(y-point)
        metrics={k:v.cpu() for k,v in measures(y,point,mask,ref,point-ref).items()}
        metrics.update(low=energy[...,0].cpu(),high=energy[...,1:].sum(-1).cpu())
        panel.append(long_rows(table,SEED,"numeric_spatial_replay",arm,metrics))
    raw=pd.concat(panel,ignore_index=True)
    baseline=OLD/"numeric"/"score"
    trusted(baseline,"leads.csv.gz")
    prev=pd.read_csv(baseline/"leads.csv.gz").query('arm=="frozen" and seed==@SEED')
    check=raw.query('arm=="frozen"').merge(prev,on=["file","origin","rate","lead","seed"],validate="one_to_one")
    assert len(check)==len(prev)
    np.testing.assert_allclose(check.mse_x,check.mse_y,rtol=7e-6,atol=5e-9)
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    paired=analyze(raw)
    paired.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),coefficients=filestamp(fixture),inputs=src,labels=y_id,
         geometry=filestamp(known),anchor=filestamp(baseline/"receipt.json"),measured_physical_clock_matches=26,
         new_native_denoises=0,extra_training_updates=0,new_confirmation_opened=0)
    print(paired.query('lead_set=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
