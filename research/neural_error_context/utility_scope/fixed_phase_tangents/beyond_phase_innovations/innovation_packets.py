"""Assemble issued fields with identical scoring roles and hashed forecast identities."""

from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
import torch

from calibration_data import held_fold
from fit_mixed_piv import base_meta
from fit_phase import trusted
from phase_basis import basis, descriptors, fit, infer, limit, reconstruct, rms, weights
from piv_bridge import SPLITS, loaded_bridge
from ridge_field_refinement import forecast
from run_phase import OUT as PHASE, SEEDS, inputs, locked
from stage_refinement_fields import filestamp
from train_phase_state import source_data

from phase_removed_geometry import make, coefficient_terms, work_cap

HERE=Path(__file__).resolve().parent
NUM=HERE.parent.parent/"material_innovation"/"vorticity_balance"


def observed_error(x,rate,helper):
    """Two disjoint strictly observed auxiliary suffixes, physical finite differences."""
    z=[]
    for cut in (12,16):
        prior=x[:,:,:cut].contiguous()
        pred,_=helper.forecasts(prior)
        e=x[:,:,cut:cut+4]-pred
        last1=torch.cat((torch.zeros_like(e[:,:,:1]),e[:,:,:-1]),dim=2)
        last2=torch.cat((torch.zeros_like(e[:,:,:2]),e[:,:,:-2]),dim=2)
        latest=torch.where(rate[:,None,None,None,None]==1,last2,last1)
        z.append((e-latest).mean(2,keepdim=True))
    return torch.stack(z).mean(0)


def phase_source(rows,p,physical=True):
    z=torch.empty_like(p["response"])
    q=p["instant"][:,:,:2]
    s=p["scale"]
    for group,u in rows.groupby("group"):
        h=u.index.to_numpy()
        other=np.flatnonzero(rows.group.ne(group).to_numpy())
        assert len(h) and len(other)
        coef=fit(q[other],p["response"][other],weights(rows.iloc[other],q.device),.3)
        z[h]=infer(q[h],coef)
    field=reconstruct(p["q"],limit(z,p["cap"])*s,p["base"])
    return p["base"]+field


def phase_held(pack,x,native,delta,fac,scalar,path):
    phase,d,raw,ref=inputs(pack,x,native,delta,fac,scalar,1.)
    core=ref["two_band_scale"]
    z=basis(phase["aligned"],d,raw,"aligned")
    trusted(path,"fit.pt")
    p=torch.load(path/"fit.pt",map_location="cpu",weights_only=True)["phase_lead"]
    heads={k:v.cuda() for k,v in p.items()}
    out=infer(descriptors(pack,"lead"),heads)*pack.scale.flatten()[:,None,None]
    return core+reconstruct(z,limit(out,rms(raw)),core),core


def input_tensors(x,n,h,anchor,base,intermediate,rate,helper):
    cap=work_cap(base,anchor,n,h)
    z,r,rank=make(x,n,h,anchor,base,rate,cap,intermediate)
    s=x.square().mean((1,2,3,4)).sqrt().clamp_min(1e-4)
    e=observed_error(x,rate,helper)
    torch.backends.cuda.matmul.allow_tf32=False
    wav=e.roll((x.shape[-2]//4,x.shape[-1]//2),dims=(-2,-1))
    f={}
    for k,v in z.items():
        o=coefficient_terms(v,e.expand(-1,-1,base.shape[2],-1,-1))/s[:,None,None]
        displaced=coefficient_terms(v,wav.expand(-1,-1,base.shape[2],-1,-1))/s[:,None,None]
        f[k]=dict(aligned=o,shifted=displaced)
    t=torch.arange(1,base.shape[2]+1,device=x.device,dtype=x.dtype)[None,:,None].expand(len(x),-1,-1)
    lead=torch.cat((t/20,(rate.float()/2)[:,None,None].expand_as(t)),dim=-1)
    return dict(base=base,bands=z,budget=r,rank=rank,context=f,lead=lead,scale=s[:,None,None])


def training(seed,fold,bank,fac,scalar,helper):
    rows,y,p=source_data(seed,fold,bank,fac,scalar,helper)
    table=pd.DataFrame(bank["rows"]).reset_index().rename(columns={"index":"raw_idx"})
    ids=rows.merge(table[["file","group","origin","rate","raw_idx"]],
                  on=["file","group","origin","rate"],validate="one_to_one").raw_idx.to_numpy()
    k=f"{seed}/{fold}"
    n,h,x=(bank["raw"][k][ids].cuda() for k in ("native","h","x"))
    anchor=.5*(bank["specialist"][k][ids]+bank["additive"][k][ids]).cuda()
    base=phase_source(rows,p)
    data=input_tensors(x,n,h,anchor,base,p["base"],torch.as_tensor(rows.rate.to_numpy(),device=x.device),helper)
    return rows,y,data


def measured(seed,fold,cache,helper):
    scope,m,p,y,r=held_fold(fold,seed,cache)
    meta,*_=loaded_bridge(fold)
    ids=np.flatnonzero(meta.panel.eq(scope)&meta.group.isin(SPLITS[fold]))
    assert base_meta(meta.iloc[ids]).input_sha256.tolist()==m.input_sha256.tolist()
    w,fac,scalar,identity=locked(seed,fold)
    n=r["native"].cuda()
    x=cache[2]["x"][ids].cuda()
    h=cache[2]["h"][ids].cuda()
    d=forecast(p,w)-p.mean
    path=PHASE/str(seed)/str(fold)
    base,intermediate=phase_held(p,x,n,d,fac,scalar,path)
    q=input_tensors(x,n,h,p.mean,base,intermediate,torch.as_tensor(m.rate.to_numpy(),device=x.device),helper)
    return scope,m,y,q,dict(weights=identity,phase_fit=filestamp(path/"receipt.json"))


def numeric_inputs():
    original=NUM/"calibrated_transfer"
    stronger=NUM/"aligned_innovations"/"transfer"
    a=json.loads((original/"issue.json").read_text())
    b=json.loads((stronger/"issued.json").read_text())
    assert a["native_window_labels"]==[99,66,33,0] and a["observed_only"]
    assert a["issued_sha256"]==b["old_native_issuance_sha256"] and b["new_native_denoises"]==0
    cache=Path(os.environ.get("DIPRED_INNOVATION_TRANSFER_CACHE","/tmp/dipred-innovation-transfer"))
    f=cache/f'{b["freeze"][:20]}-issued.pt'
    assert filestamp(f)==b["cache_sha256"] and b["independent_confirmation_opened"]==0
    # Read only the older registered forecast serialization after exact hash verification.
    p=torch.load(f,map_location="cpu",weights_only=False)
    assert len(p["meta"])==52 and len(p["x"])==52
    rows=pd.DataFrame(p["meta"])
    assert rows.file.nunique()==13
    return p,rows,dict(issue_receipt=filestamp(stronger/"issued.json"),numeric_cache=b["cache_sha256"])


def numeric_targets():
    original=NUM/"calibrated_transfer"
    a=json.loads((original/"issue.json").read_text())
    t=json.loads((original/"target.json").read_text())
    assert t["issued_sha256"]==a["issued_sha256"] and t["independent_confirmation_files_opened"]==0
    root=Path(os.environ.get("DIPRED_CALIBRATED_TRANSFER_CACHE","/tmp/dipred-calibrated-transfer-v1"))
    p=root/t["target_path"]
    assert filestamp(p)==t["target_sha256"]
    return torch.load(p,map_location="cpu",weights_only=False),filestamp(original/"target.json")
