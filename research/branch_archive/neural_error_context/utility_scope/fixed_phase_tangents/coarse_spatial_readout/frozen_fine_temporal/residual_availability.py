"""Offline previous-residual diagnostic on locked strong physical forecasts."""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from fine_anchor import HERE, registered_inputs
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from gradient_features import pool2
from hidden_resolution import block_mean, grow
from run_gradient_probe import CACHE, TRANSFER, archive, point_scores, weights
from run_temporal import designs
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

WHERE = HERE/"availability"
FAMILIES = ("coarse","fine")
READERS = ("legal","truth","shifted")
RIDGE = .02


def compact(v, band):
    if band=="coarse":
        return F.avg_pool3d(v,(1,4,4))
    return v-block_mean(v)


def field(z,band):
    return grow(z,8 if band=="coarse" else 2)


def local_inputs(q, center, truth, scale, band):
    # Shared history, error magnitude and level features, followed by the explicit path.
    selected=torch.cat((q[:,:16],q[:,34:54]),1)
    clock=q[:,14:16, :, :1, :1]
    timed=torch.cat((selected,selected*clock[:,:1]),1)
    q=compact(timed,band)
    if band=="coarse":
        absolute_clock=clock.expand(-1,-1,-1,*q.shape[-2:])
        q=torch.cat((q,absolute_clock,torch.ones_like(absolute_clock[:,:1])),1)
    response=compact(pool2((truth-center)/scale),band)
    return q,response


def previous(x):
    return torch.cat((torch.zeros_like(x[:,:,:1]),x[:,:,:-1]),dim=2)


def displaced(v):
    return v.roll((v.shape[-2]//2,v.shape[-1]//2),dims=(-2,-1))


def prepare_lags(q,r):
    z=previous(r)
    other=displaced(z)
    torch.testing.assert_close(other.square().sum((1,2,3,4)),z.square().sum((1,2,3,4)),rtol=2e-6,atol=5e-8)
    return q,torch.cat((q,z),1),torch.cat((q,other),1)


def moments(x, y, scale, w):
    factor = scale*w[:,None,None,None,None]
    a=(x*factor).flatten(2)
    b=(y*factor).flatten(2)
    return (a@a.transpose(1,2)).sum(0).double(),(a@b.transpose(1,2)).sum(0).double()


def learn(ready,target,metadata):
    q,frozen,s=ready
    q=q["aligned"]
    m,n=metadata
    w=torch.cat((weights(m),weights(n)))
    assert len(q)==len(w)==len(target)
    out={}
    for band in FAMILIES:
        sums={}
        for j in range(0,len(q),12):
            i=slice(j,j+12)
            x,r=local_inputs(q[i],frozen[i],target[i].cuda(),s[i],band)
            for arm, lagged in zip(READERS,prepare_lags(x,r)):
                a,b=moments(lagged,r,s[i],w[i])
                if arm in sums:
                    sums[arm][0].add_(a)
                    sums[arm][1].add_(b)
                else:
                    sums[arm]=(a,b)
        out[band]={}
        for arm,(a,b) in sums.items():
            regularizer=RIDGE*a.diag().mean()*torch.eye(len(a),device=a.device)
            out[band][arm]=torch.linalg.solve(a+regularizer,b).T.float().cpu()
    return out


def linear(x,m):
    return torch.einsum("oc,ncthw->nothw",m.to(x),x)


def paired_steps(q,state,coef):
    return torch.cat([linear(torch.cat((x,z),1),coef)
                      for x,z in zip(q.split(1,dim=2),state.split(1,dim=2))],dim=2)


def online(x, coef, first=None):
    turns=[]
    state=torch.zeros_like(x[:,:2,:1])
    for lead,v in enumerate(x.split(1,dim=2)):
        if lead==1 and first is not None:
            state=first
        state=linear(torch.cat((v,state),dim=1),coef)
        turns.append(state)
    return torch.cat(turns,2)


def estimates(ready,y,readers):
    raw,anchor,scale=ready
    x=raw["aligned"]
    outputs={"frozen_fine":anchor.cpu()}
    for band in FAMILIES:
        q,r=local_inputs(x,anchor,y.cuda(),scale,band)
        lag=previous(r)
        point=dict(legal=linear(q,readers[band]["legal"]),
                   true_previous=paired_steps(q,lag,readers[band]["truth"]),
                   shifted_truth=paired_steps(q,displaced(lag),readers[band]["shifted"]),
                   first_only=online(q,readers[band]["truth"],first=r[:,:,:1]),
                   free=online(q,readers[band]["truth"]),
                   zero_state=paired_steps(q,torch.zeros_like(r),readers[band]["truth"]))
        if band=="fine":
            point={key:v-block_mean(v) for key,v in point.items()}
        for key,v in point.items():
            outputs[f"{band}_{key}"]=(anchor+field(v,band)*scale).cpu()
        head=[outputs[f"{band}_{k}"][:,:,:1] for k in ("true_previous","first_only","free","zero_state")]
        assert all(torch.equal(head[0], v) for v in head[1:])
    return outputs


def run():
    setup()
    torch.set_num_threads(4)
    WHERE.mkdir(exist_ok=True)
    note=trusted(TRANSFER,"registration.csv")
    labels_file=archive(note,"targets_file","targets_sha256")
    modes={}
    for fold in (0,1,2):
        design,_,y,binding=designs(fold)
        m,n,*_=registered_inputs(fold)
        heads=learn(design,y,(m["fitting"][0]["rows"],n["rows"]))
        dest=WHERE/str(fold)
        dest.mkdir(exist_ok=True)
        torch.save(heads,dest/"readouts.pt")
        save(dest,anchor=binding["cache_sha256"],source=len(y),ridge=RIDGE,prior_residual_lag=1)
        modes[fold]=heads
        print("Fitted prior-residual diagnostic",fold,flush=True)
    # Numerical held labels are first loaded after every reader is fixed.
    labels=torch.load(labels_file,map_location="cpu",weights_only=True)
    result=[]
    for fold in (0,1,2):
        _,held,_,_=designs(fold)
        m,_,_,parts,ids=registered_inputs(fold)
        for scope,q in held.items():
            if scope=="measured_original":
                record,target,_=m["held"]
            else:
                record,target=parts[scope],labels[f"{fold}/{scope}"]
            candidates=estimates(q,target,modes[fold])
            result.append(point_scores(record,target,q[1].cpu(),candidates,scope,fold))
    data=pd.concat(result,ignore_index=True)
    data=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),
                     late5=data.mse.where(data.lead.ge(16)))
    data.to_csv(WHERE/"physical_leads.csv.gz",index=False,compression=GZIP)
    rows=[]
    for scope,frame in data.groupby("scope"):
        metric_names=("mse","first","early5","late5","dynamic","lag1","lag4")
        case=files(frame,["arm"],metric_names)
        for metric in metric_names:
            p=case[metric].unstack("arm")
            for band in FAMILIES:
                arms=[f"{band}_{x}" for x in ("legal","true_previous","shifted_truth","first_only","free","zero_state")]
                for a in arms:
                    for b in ("frozen_fine",f"{band}_legal",f"{band}_true_previous"):
                        if a!=b:
                            rows.append(dict(scope=scope,metric=metric,band=band,arm=a,reference=b,**boot(p[[a,b]],gain)))
    paired=pd.DataFrame(rows)
    paired.to_csv(WHERE/"paired.csv",index=False)
    save(WHERE,code=filestamp(__file__),protocol=filestamp(HERE/"ORACLE_PROTOCOL.md"),
         prediction_role="offline privileged prior residual except legal, free and zero state arms",
         ridge=RIDGE,trained_readouts=3*len(FAMILIES)*len(READERS),new_native_denoises=0,new_confirmation_opened=0)
    print(paired.query('metric=="mse" and reference=="frozen_fine"')[["scope","arm","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    with torch.inference_mode():
        run()
