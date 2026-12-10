"""Prepare target-free spatial fields and strictly observed error supports."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_phase import trusted
from innovation_assay import exact_pairs
from innovation_packets import NUM, numeric_inputs, numeric_targets
from local_ceiling import read_bank
from native_after_history import OUT as PHASE_COMPLEMENT
from stage_refinement_fields import filestamp

from replay_spatial_competitor import FORECAST, OUT as SPATIAL_REPLAY
from smoothing_scope import filters
from screen import fit as fit_spatial, legal_prediction
from transport_directions import group

from spatial_model import ARMS, haar, inverse_haar


HERE=Path(__file__).resolve().parent
ARCHIVE=FORECAST/"data_receipt.json"
ORIGINAL_READER=FORECAST/"smoothing_scope"/"receipt.json"


@torch.no_grad()
def archive(role):
    receipt=json.loads(ARCHIVE.read_text())
    assert receipt["window_manifest"]==filestamp(FORECAST/"windows.csv")
    from data import CACHE
    path=CACHE/f"{role}.pt"
    assert filestamp(path)==receipt["roles"][role]["cache_sha"]
    q=torch.load(path,map_location="cpu",weights_only=False)
    m=pd.DataFrame(q["records"])
    assert len(m)==receipt["roles"][role]["windows"]
    return m,q["fields"],receipt["roles"][role]["cache_sha"]


@torch.no_grad()
def fixed_space(x,center,table,mode,native=None,truth=None):
    """Use group-out coefficients for source features, original locked coefficients for issuance."""
    with torch.enable_grad():
        steps,cue=filters(x,center,table,native)
    space=steps["space"]
    if truth is None:
        r=json.loads(ORIGINAL_READER.read_text())
        assert r["code"]==filestamp(FORECAST/"smoothing_scope.py")
        w={int(rate):torch.as_tensor(c["space"],device=x.device,dtype=torch.float64)
           for rate,c in r["weights"][mode].items()}
        return legal_prediction(center,space,cue,table.rate,w).detach()
    result=torch.empty_like(center)
    e=group((truth-center).double())
    for g,v in table.groupby("group"):
        hit=v.index.to_numpy()
        train=np.flatnonzero(table.group.ne(g).to_numpy())
        s=table.iloc[train].reset_index(drop=True)
        assert g not in set(s.group)
        derived=fit_spatial(s,{"space":space[train]},cue[train],e[train])
        w={k:a["space"] for k,a in derived.items()}
        result[hit]=legal_prediction(center[hit],space[hit],cue[hit],v.rate,w).detach()
    return result


def support_fields(observed,helper):
    fields=[]
    for cut in (12,16):
        predicted,_=helper.forecasts(observed[:,:,:cut].contiguous())
        r=observed[:,:,cut:cut+4]-predicted
        fields.extend((r.mean(2,keepdim=True),r[:,:,-1:]-r[:,:,:1]))
    return fields


@torch.no_grad()
def target_free(observed,native,history,center,history_center,rate,helper):
    b,_,t,h,w=observed.shape
    assert t==20 and h%2==0 and w%2==0
    assert observed.shape==native.shape==history.shape==center.shape==history_center.shape
    scale=observed.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1e-4)
    time=torch.arange(1,21,device=observed.device,dtype=observed.dtype).reshape(1,1,t,1,1)/20
    dt=rate.to(observed)[:,None,None,None,None]/2
    clock=torch.cat((time.expand(b,1,t,h//2,w//2),dt.expand(b,1,t,h//2,w//2)),dim=1)
    last=observed[:,:,-1:].expand_as(observed)
    absent=torch.zeros_like(observed)
    fields={
        False:(observed,last,native,history,center,native-history),
        True:(observed,last,absent,history,history_center,absent),
    }
    support=support_fields(observed,helper)
    z=torch.cat([a.expand_as(observed) for a in support],dim=1)
    ot={
        "signed":haar(z/scale),
        "shifted":haar(z.roll((h//4,w//2),dims=(-2,-1))/scale),
        "empty":torch.zeros_like(haar(z/scale)),
    }
    queries={}
    for arm,(name,_,history_only) in ARMS.items():
        physical=haar(torch.cat(fields[history_only],dim=1)/scale)
        queries[arm]=torch.cat((physical,ot[name],clock),dim=1).contiguous()
    assert all(v.shape==(b,82,t,h//2,w//2) for v in queries.values())
    return dict(query=queries,scale=scale,center=center,history_center=history_center)


def audit_haar(x):
    q=haar(x)
    torch.testing.assert_close(inverse_haar(q),x,atol=2e-7,rtol=2e-6)
    torch.testing.assert_close(q.square().sum((1,3,4)),x.square().sum((1,3,4)),rtol=2e-6,atol=2e-9)


@torch.no_grad()
def numerical_source(role,helper):
    r,m,s=archive(role)
    x,n,h,mid,y=(m[k].cuda() for k in ("x","native","history_endpoint","midpoint","y"))
    truth=y if role=="fit" else None
    hpoint=fixed_space(x,h,r,"history_endpoint",truth=truth)
    centre=fixed_space(x,mid,r,"midpoint",native=n,truth=truth)
    rate=torch.as_tensor(r.rate.to_numpy(),device=x.device)
    audit_haar(x[:2])
    p=target_free(x,n,h,centre,hpoint,rate,helper)
    p["meta"],p["truth"],p["hash"]=r,y,s
    p["references"]={k:m[k] for k in m if k not in ("x","y")}
    p["references"].update(frozen_spatial=centre.cpu(),frozen_history_spatial=hpoint.cpu())
    return p


@torch.no_grad()
def development(helper):
    raw,m,src=numeric_inputs()
    labels,y_id=numeric_targets()
    assert pd.DataFrame(labels["rows"])[["file","origin","rate"]].equals(m[["file","origin","rate"]])
    y=labels["y"].cuda()
    exact_pairs(m,raw["x"],y,26)
    geometry=NUM/"calibrated_transfer"/"freeze.json"
    reg=json.loads(geometry.read_text())
    table=m[["file","group","rate","origin","boundary"]].copy().assign(dt=.02*m.rate,dx=reg["projected_dx"],dy=reg["projected_dy"])
    x=raw["x"].cuda()
    issue=raw["predictions"]
    n,h,mid=(issue[k].cuda() for k in ("native","spatial_history","spatial_midpoint"))
    prior=read_bank(PHASE_COMPLEMENT,"numeric")["42"]["point"]["frozen"].cuda()
    high=fixed_space(x,prior,table,"midpoint")
    low=fixed_space(x,mid,table,"midpoint")
    rate=torch.as_tensor(table.rate.to_numpy(),device=x.device)
    common={k:issue[k] for k in ("native","simple_refit","strong_direct","strong_state_history","fforma6","empirical","linear") if k in issue}
    common.update(frozen=frozen_cpu(prior),frozen_spatial=frozen_cpu(high),midpoint=frozen_cpu(mid),
                  midpoint_spatial=frozen_cpu(low),frozen_history_spatial=h.cpu())
    for point,c in (("strong",high),("midpoint",low)):
        pack=target_free(x,n,h,c,h,rate,helper)
        pack.update(meta=table,truth=y,hash=dict(**src,target=y_id,geometry=filestamp(geometry)),
                    references=common)
        yield point,pack


def frozen_cpu(field):
    return field.detach().cpu()
