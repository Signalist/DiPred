"""Diagnose lawful observed texture scale and previously scored correction energy."""

from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from boundary_data import load_fold
from fit_phase import save,trusted
from hidden_resolution import block_mean
from stage_refinement_fields import filestamp
from support_utility import past_fields
from train_fresh_state import CACHE


HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"hidden_boundary_task"
OUT=HERE/"scale_diagnostic"


def spatial(x):
    v=F.avg_pool3d(x,(1,2,2))
    return v-block_mean(v)


def components(x):
    detail=spatial(x)
    g=x.square().mean((1,2,3,4)).sqrt().clamp_min(.003)
    relative=detail.square().mean((1,2,3,4)).sqrt()/g
    increment=detail.diff(dim=2).square().mean((1,2,3,4)).sqrt()/g
    return dict(speed=g.numpy(),relative_fine_rms=relative.numpy(),relative_fine_step_rms=increment.numpy())


def score(a,s,j):
    x=a["x"]
    meta=pd.DataFrame(a["rows"])[["file","group","rate","boundary"]]
    return meta.assign(fold=j,scope=s,**components(x))


def run():
    torch.set_num_threads(4)
    pieces=[]
    for j in (0,1,2):
        batch,_=load_fold(j)
        for k in ("fitting","held"):
            pieces.append(score(batch[k][0],"measured_"+k,j))
    root=PREVIOUS/"numerical_transfer"
    note=trusted(root,"registration.csv")
    f=CACHE/note["packet_file"]
    assert filestamp(f)==note["packet_sha256"]
    numeric=torch.load(f,map_location="cpu",weights_only=True)
    for name,a in numeric.items():
        j,k=name.split("/")
        pieces.append(score(a,k,int(j)))
    raw,p,mask,observation,reference=past_fields()
    f=pd.DataFrame(raw["rows"]).assign(rate=2,boundary=lambda d:d.origin)
    pieces.append(score(dict(x=p["observed"],rows=f.to_dict("records")),"poitiers",3))
    data=pd.concat(pieces,ignore_index=True)
    fields=["speed","relative_fine_rms","relative_fine_step_rms"]
    known=data.groupby(["scope","file"])[fields].mean().groupby(level="scope")
    by_file=known.agg(["mean","median","std","min","max"])
    by_rate=data.groupby(["scope","rate","file"])[fields].mean().groupby(level=["scope","rate"]).mean()
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT/"observed_windows.csv",index=False)
    by_file.to_csv(OUT/"file_distributions.csv")
    by_rate.to_csv(OUT/"cadence_distributions.csv")
    # Score-side diagnostics are separate from the past-only representation.
    paths=[
        (PREVIOUS/"resolution_replication","detail_signed","held_measured"),
        (PREVIOUS/"numerical_transfer"/"scores","detail_signed",None),
        (PREVIOUS/"facility_transfer","detail_signed","poitiers"),
    ]
    rows=[]
    cols=["energy","alignment","base","mse","utility"]
    for loc,method,label in paths:
        trusted(loc,"physical_leads.csv.gz")
        s=pd.read_csv(loc/"physical_leads.csv.gz",low_memory=False).query('arm==@method')
        if "checkpoint" in s:
            s=s[s.checkpoint.eq(384)]
        x=s.groupby(["scope","file","seed"])[cols].mean().groupby(level=["scope","file"]).mean().groupby(level="scope").mean()
        if label is not None:
            x.index=[label]
        rows.append(x)
    rip=pd.concat(rows)
    rip["relative_energy"]=rip.energy/rip.base
    rip["utility_at_pooled_oracle"]=((rip.alignment.clip(lower=0)**2/rip.energy).clip(lower=0))/rip.base
    rip.to_csv(OUT/"fixed_correction_budget.csv")
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"PROTOCOL.md"),numerical_registration=note["packet_sha256"],
         old_real_reference=reference["sha256"],old_real_mask=observation["masks_sha256"],
         new_native_denoises=0,new_confirmation_opened=0)
    print("Lawful observed finest-scale RMS",by_file.relative_fine_rms["mean"].to_string(),flush=True)
    print(rip.to_string(),flush=True)


if __name__=="__main__":
    run()
