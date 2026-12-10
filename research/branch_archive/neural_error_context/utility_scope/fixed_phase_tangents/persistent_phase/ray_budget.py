"""Separate direction from amplitude using the same full-grid budget as the phase oracle."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, held_fold
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from phase_basis import rms
from ridge_field_refinement import forecast
from run_phase import OUT as PHASE, SEEDS, locked
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp, trusted_bank
from transfer_bridge import OUT


def summarize(a,scope):
    values=["reference","matched_positive","matched_signed"]
    files=a.groupby(["group","file","seed","variant"])[values].mean().groupby(["group","file","variant"]).mean()
    sections=[]
    for k,z in files.groupby(level="variant"):
        for measure in values[1:]:
            sections.append(dict(scope=scope,variant=k,measure=measure,**boot(z[[measure,"reference"]],gain)))
    return sections


def budgets(a,global_norm,natural_norm):
    # Norm cap is full-grid. The regression dot and energy remain under each score mask.
    assert len(a)==len(global_norm)==len(natural_norm) and np.isfinite(global_norm).all()
    multiplier=np.divide(global_norm,natural_norm,out=np.zeros_like(global_norm),where=natural_norm>1e-13)
    theta=a.alignment.to_numpy()/a.energy.to_numpy().clip(min=1e-25)
    e,a0=a.energy.to_numpy(),a.alignment.to_numpy()
    pos=np.minimum(np.maximum(theta,0),multiplier)
    signed=np.clip(theta,-multiplier,multiplier)
    return a.assign(global_cap=global_norm,ray_rms=natural_norm,
                    matched_positive=a.reference-2*a0*pos+e*pos**2,
                    matched_signed=a.reference-2*a0*signed+e*signed**2)


@torch.inference_mode()
def run():
    from dataset_v5 import LOCAL

    setup()
    torch.set_num_threads(4)
    cache=held_archive()
    result={}
    for seed in SEEDS:
        for j in range(4):
            w,_,_,_=locked(seed,j)
            scope,meta,p,_,_=held_fold(j,seed,cache)
            cap=rms(forecast(p,w)-p.mean).cpu().numpy()
            loc=OUT/str(seed)/str(j)
            trusted(loc,"paired_leads.csv.gz")
            a=pd.read_csv(loc/"paired_leads.csv.gz").query('task=="future"').copy()
            ids=meta[["file","input_sha256"]].copy()
            r=ids.loc[ids.index.repeat(20)].reset_index(drop=True).assign(
                lead=np.tile(np.arange(1,21),len(meta)),cap=cap.reshape(-1))
            z=a.merge(r,on=["file","input_sha256","lead"],validate="many_to_one")
            q=budgets(z,z.cap.to_numpy(),z.energy.to_numpy().clip(min=0)**.5)
            result.setdefault(scope,[]).append(q)
    p=OUT/"poitiers"
    note=trusted(p,"short.csv.gz")
    local=LOCAL/"fixed_blend_residual"/note["cache"]
    assert filestamp(local)==note["cache_sha"]
    saved=torch.load(local,map_location="cpu",weights_only=True)
    orig,rec=trusted_bank("poitiers_predictions")
    assert not rec["read_future"]
    a=pd.read_csv(p/"scored"/"paired_leads.csv.gz").query('task=="future"')
    raw=pd.DataFrame(orig["rows"])[["file","origin"]]
    register=raw.loc[raw.index.repeat(20)].reset_index(drop=True).assign(lead=np.tile(np.arange(1,21),len(raw)))
    for key,vals in saved.items():
        b=orig["fields"]
        cap=rms(b[f"{key}/matched_ridge"]-b[f"{key}/fixed_half"]).flatten().numpy()
        for arm, (d,_) in vals["fields"].items():
            q=a[a.seed.eq(int(key))&a.variant.eq(arm)].merge(
                register.assign(cap=cap,ray=rms(d).flatten().numpy()),on=["file","origin","lead"],validate="one_to_one")
            result.setdefault("poitiers",[]).append(budgets(q,q.cap.to_numpy(),q.ray.to_numpy()))
    section=OUT/"ray_budget"
    section.mkdir(exist_ok=True)
    tables=[]; all_data=[]
    for scope,parts in result.items():
        x=pd.concat(parts,ignore_index=True)
        all_data.append(x)
        tables.extend(summarize(x,scope))
        prior=pd.read_csv(PHASE/"comparison"/scope/"offline_ceiling.csv").query('rate=="pooled" and basis=="aligned"')
        ref=x.groupby(["file","seed"]).reference.mean().groupby("file").mean().mean()
        np.testing.assert_allclose(ref,prior.base_mse.iloc[0],rtol=8e-6,atol=5e-10)
    table=pd.DataFrame(tables)
    table.to_csv(section/"paired.csv",index=False)
    pd.concat(all_data,ignore_index=True).to_csv(section/"paired_leads.csv.gz",index=False,compression=GZIP)
    save(section,code=filestamp(__file__),came_from_sealed_points=True,no_rescore_labels=True,
         new_native_denoises=0,new_confirmation_opened=0)
    print(table.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
