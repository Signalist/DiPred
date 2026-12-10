"""Compare realized corrections and bases at exact shared target snapshots."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from direction_data import device, prepare, subsets
from fit_proposal import final_proposal,location
from kinematics_data import digest
from readout_data import CENTERS,batches,frozen_state
from score_directions import PRIOR

HERE=Path(__file__).resolve().parent
FAST=slice(1,20,2)
SLOW=slice(0,10)
THRESH=(3913.5,8835.5)
SCOPES=("all","cylinder_low","cylinder_high")


def audit_pair(header,y,x):
    assert len(header)%2==0
    for fine,coarse in zip(header[::2],header[1::2]):
        for k in ("domain","file","group","member","boundary","time_observed"):
            assert fine[k]==coarse[k], (k,fine,coarse)
        assert fine["rate"]==1 and coarse["rate"]==2
        assert np.isclose(2*fine["dt"],coarse["dt"],rtol=1e-8,atol=1e-10)
        fi=fine["time_first_target"] + fine["dt"]*(1+2*np.arange(10))
        ci=coarse["time_first_target"] + coarse["dt"]*np.arange(10)
        np.testing.assert_allclose(fi,ci,rtol=0,atol=2e-7)
    assert torch.equal(y[::2,FAST],y[1::2,SLOW])
    assert torch.equal(x[::2,:,1:20:2],x[1::2,:,10:20])


def gather(x):
    return x[::2,FAST],x[1::2,SLOW]


def flatten(x):
    """Per original spatial patch, flatten the shared temporal support."""
    return x.movedim(1,3).flatten(3,4)


def dot(a,b):
    return (a*b).mean(-1)


def normalize(x):
    mag=dot(x,x).clamp_min(0).sqrt()
    return x/mag[...,None].clamp_min(3e-7),mag


def orthogonal(a,b):
    u,n=normalize(a)
    v,m=normalize(b-dot(b,u)[...,None]*u)
    good=(n>2e-6)&(m>2e-6)
    return (u,v),good


def valid_axes(u,v):
    uf,us=gather(u)
    vf,vs=gather(v)
    f,validf=orthogonal(flatten(uf),flatten(vf))
    s,valids=orthogonal(flatten(us),flatten(vs))
    use=validf & valids
    return f,s,use


def as_dtype(x):
    return x.detach().cpu().numpy()


def energy(x):
    return x.square().mean(tuple(range(1,x.ndim)))


def fields_for_pair(header,center,forecast,y,u,b,scope,seed,learned):
    f,s,eligible=valid_axes(u,b)
    mask=eligible.float()
    gram=torch.stack([dot(v,w)*mask for v in f for w in s],-1)
    denom=mask.sum((1,2)).clamp_min(1)
    means=(gram.sum((1,2))/denom[:,None])
    overlap=(gram.square().sum((1,2,3))/denom)/2
    active=mask.mean((1,2))
    residuals=gather(y-forecast)
    delta=[]
    if learned is not None:
        correction=(learned[:,None,:,:,0,None]*u+learned[:,None,:,:,1,None]*b)
        delta=gather(correction)
    lines=[]
    score_rows=[]
    for pair,info in enumerate(header[::2]):
        lines.append(dict(info,center=center,fit_scope=scope,seed=seed,
            native_cos=float(means[pair,0]),derivative_cos=float(means[pair,3]),
            overlap=float(overlap[pair]),active_rank_fraction=float(active[pair])))
    for side,r in enumerate(residuals):
        native_basis=(f,s)[side]
        other_basis=(s,f)[side]
        for name,basis in (("resident_rank2",native_basis),("transferred_rank2",other_basis)):
            error=flatten(r)
            projected=sum(x*dot(error,x)[...,None]*mask[...,None] for x in basis)
            # Restore (B,10,4,8,128) for all ten raw lead scores.
            model=projected.reshape(len(r),4,8,10,128).movedim(3,1)
            if name=="resident_rank2":
                data={"frozen":r,name:r-model}
            else:
                data[name]=r-model
        if learned is not None:
            actual=delta[side]
            alien=delta[1-side]
            er=energy(r)
            actual_e=energy(actual)
            actual_a=(r*actual).mean((1,2,3,4))
            actual_gain=2*actual_a-actual_e
            torch.testing.assert_close(er-energy(r-actual),actual_gain,atol=2e-8,rtol=2e-4)
            e_a=energy(alien)
            rescaled=alien*(actual_e/e_a.clamp_min(1e-14)).sqrt()[:,None,None,None,None]
            alpha=(actual_a/actual_e.clamp_min(1e-14)).clamp_min(0)
            data.update(issued=r-actual,substituted=r-alien,substituted_same_energy=r-rescaled,
                        positive_ray=r-alpha[:,None,None,None,None]*actual)
            for line,eg,al,al_2,est in zip(lines,actual_e,actual_a,alpha,actual_gain):
                suffix=f"_rate{side+1}"
                line.update({f"issued_energy{suffix}":float(eg),f"issued_alignment{suffix}":float(al),
                            f"positive_ray_gain{suffix}":float(al_2),f"risk_gain{suffix}":float(est)})
        for name,error in data.items():
            metric=as_dtype(error.square().mean((2,3,4)))
            for rec,var in zip(header[::2],metric):
                score_rows.extend(dict(role=rec["role"],domain=rec["domain"],file=rec["file"],group=float(rec["group"]),
                    boundary=rec["boundary"],dt=rec["dt"],center=center,fit_scope=scope,seed=seed,member_rate=side+1,
                    arm=name,shared_lead=i+1,physical_lead_time=(i+1)*2*rec["dt"],mse=float(m))
                    for i,m in enumerate(var))
    return lines,score_rows


def weights():
    models={}
    for scope in SCOPES:
        for seed in ((42,7,109) if scope!="cylinder_low" else (42,)):
            model,p=final_proposal(location("proposal",scope,seed),scope,seed,82)
            models[scope,seed]=(model,p)
    return models


@torch.inference_mode()
def run():
    device()
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    state=frozen_state()
    models=weights()
    pairs=[]
    scores=[]
    for role in ("sim_validation",):
        raw=prepare(role)
        ids=subsets(raw,role)
        offset=0
        for meta,y,scale,views in batches(role,state):
            x=raw["x"][ids[offset:offset+len(meta)]].cuda()
            offset+=len(meta)
            audit_pair(meta,y,x)
            for center in CENTERS:
                c,u,axes,feature=views[center]
                for (scope,seed),(model,_) in models.items():
                    if center=="ordinary_logit" and (scope,seed)!=("all",42):
                        continue
                    if center=="ordinary_logit":
                        coef=None
                        keep=list(range(len(meta)))
                    else:
                        coef=model(feature,scale[:,0,...,0])
                        keep=[i for i,r in enumerate(meta) if scope=="all" or
                              (r["domain"]=="numerical_cylinder" and (float(r["group"])<=THRESH[0]
                               if scope=="cylinder_low" else float(r["group"])>=THRESH[1]))]
                    if not keep:
                        continue
                    sel=coef[keep] if coef is not None else None
                    a,b=fields_for_pair([meta[i] for i in keep],center,c[keep],y[keep],u[keep],
                                         axes["aligned"][keep],scope,seed,sel)
                    pairs.extend(a)
                    scores.extend(b)
        assert offset==240
    d=pd.DataFrame(scores)
    assert not d.duplicated(["file","domain","boundary","center","fit_scope","seed","member_rate","arm","shared_lead"]).any()
    d.to_csv(HERE/"matched_leads.csv.gz",index=False)
    pd.DataFrame(pairs).to_csv(HERE/"matched_geometry.csv",index=False)
    (HERE/"direction_receipt.json").write_text(json.dumps(dict(code=digest(HERE/"shared_directions.py"),
       prior=digest(PRIOR),paired_windows=240,shared_frames=10,
       weights={str(k):digest(v[1]) for k,v in models.items()},new_native_calls=0,
       truth_only=("resident_rank2","transferred_rank2","positive_ray"),
       new_prospective_records=0),indent=2)+"\n")


if __name__=="__main__":
    run()
