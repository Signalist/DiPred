"""Offline ablation of whether observed fine-grid measurements help later detail."""

import json

import pandas as pd
import torch
from torch.nn import functional as F

from analyze_alignment import paired, render
from band_basis import bands
from fit_material import METRICS, set_device
from kinematics_data import digest
from measured_overlap import IDENT
from physical_metrics import rows
from revision_data import load_roles
from revision_refs import compare_simple
from sampling_check import H,W,reconstructions
from visible_contrast import BASE,HERE,embed,features,normals,output,solve

DEST=HERE/"past_sampling"
STRATA=((0,1),(1,5),(5,10),(10,20))
ARMS=("coarse_proxy","observed_fine","misplaced_fine")


def coarse_reconstruction(x):
    d=F.pad(x,(1,1,1,1,0,0),mode="replicate")
    return .25*(d[:,:,:,:-2,1:-1]+d[:,:,:,2:,1:-1]+d[:,:,:,1:-1,:-2]+d[:,:,:,1:-1,2:])


def memory(history):
    sub=bands(history)[0]
    last=sub[:,:,-1:]
    mean=sub[:,:,-5:].mean(2,keepdim=True)
    velocity=last-sub[:,:,-3:-2]
    return torch.cat((last,mean,velocity),dim=1).permute(0,2,3,4,1)


def score_cases(bank,idx,diagnostic):
    y,base,ordinary=(bank[k] for k in ("y",BASE,"ordinary_logit"))
    c=.5*(base+ordinary)
    predictions={BASE:base,"native":bank["native"],"ordinary_logit":ordinary,"midpoint":c,**diagnostic}
    rr=[]
    subset=idx[list(IDENT)].to_dict("records")
    for k,p in predictions.items():
        rr.extend(rows(subset,k,p,y,base))
    raw=pd.DataFrame(rr)
    assert raw.groupby([*IDENT,"arm"]).lead.nunique().eq(20).all()
    raw.to_csv(DEST/"physical_leads.csv.gz",index=False)
    z=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),late5=raw.mse.where(raw.lead.ge(16)))
    keys=["role","domain","file","rate","arm"]
    f=z.groupby(keys)[list(METRICS)].mean().reset_index()
    f.to_csv(DEST/"physical_files.csv",index=False)
    out=[]
    for arm in ARMS:
        for ref in sorted(set(f.arm)-{arm}):
            for metric in METRICS[:8]:
                r=paired(f[f.arm.isin((arm,ref))],metric,"arm",arm,ref)
                out.append(dict(arm=arm,reference=ref,metric=metric,**r))
    pd.DataFrame(out).to_csv(DEST/"paired.csv",index=False)
    traces=z.groupby([*keys,"lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack(0)
    assert list(traces.index)==list(range(1,21))
    render(traces,dict(midpoint="Fixed 50/50",native="Native DiPred",simple_refit="SimpleRes",ordinary_logit="Ordinary",
                      coarse_proxy="Coarse support",observed_fine="Fine past diagnostic",misplaced_fine="Misplaced fine past"),DEST/"held")
    return len(raw)


@torch.inference_mode()
def main():
    set_device()
    DEST.mkdir(exist_ok=True)
    bank,idx,archive=load_roles(("fit","source_selection"),["x","y",BASE,"native","ordinary_logit","empirical"])
    compare_simple(bank)
    x=bank["x"]
    prior=idx.assign(origin=idx.origin-20)
    # The shared reader adds 20 to its index, so this adjustment selects exactly the already observed past.
    contrast,checked=reconstructions(prior,x)
    y=x[:,:,:,H,W]
    raw=y-contrast["curvature_cancelled"]
    mesh=(x-coarse_reconstruction(x))[:,:,:,H,W]
    detail={"coarse_proxy":mesh,"observed_fine":raw,"misplaced_fine":raw.roll((8,14),dims=(-2,-1))}
    fit=idx.role.eq("fit").to_numpy()
    test=~fit
    assert set(idx.loc[fit,"file"]).isdisjoint(idx.loc[test,"file"])
    assert len(set(idx.loc[fit,"file"]))==31 and len(set(idx.loc[test,"file"]))==15
    assert idx.groupby(["role","file"]).size().eq(3).all()
    query=features({k:v for k,v in bank.items() if k!="y"},"native_query")
    middle=.5*(bank[BASE]+bank["ordinary_logit"])
    target=bands((bank["y"]-middle)[:,:,:,H,W])[0]
    fitted,predictions={},{}
    for arm in ARMS:
        past=memory(detail[arm]).expand(-1,query.shape[1],-1,-1,-1)
        design=torch.cat((query,past),dim=-1)
        weights,coeff=[],[]
        for lo,hi in STRATA:
            value=solve(*normals(design[fit,lo:hi],target[fit,:,lo:hi]))
            weights.append(value.tolist())
            coeff.append(output(design[test,lo:hi],value))
        fitted[arm]=weights
        delta=embed(torch.cat(coeff,dim=2),middle[test])
        predictions[arm]=middle[test]+delta
    counts=score_cases({k:v[test] for k,v in bank.items()},idx.loc[test],predictions)
    pd.DataFrame(checked).rename(columns={"exact_target_frames":"exact_observation_frames"}).to_csv(DEST/"observed_frames.csv",index=False)
    rec=dict(code=digest(HERE/"past_sampling.py"),original_grid_import=digest(HERE.parent/"sampling_diagnostics"/"sampling_check.py"),
             measurement_period="20 verified past frames only",offline_alternative_sensor=True,original_fit_files=31,
             held_files=15,verified_observation_frames=sum(v["exact_target_frames"] for v in checked),
             native_calls=0,leads=counts,intervals=STRATA,archive=archive,weights=fitted,independent_confirmation_opened=0)
    (DEST/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Diagnosed",counts,"official held scores after checking observed fine-grid times",flush=True)


if __name__=="__main__":
    main()
