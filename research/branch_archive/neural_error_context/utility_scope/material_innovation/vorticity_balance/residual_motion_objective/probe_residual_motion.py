"""Source-fitted probes for remaining lagged velocity error."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from kinematics_data import digest
from motion_controls import SEEDS
from objective_joint_lead import OUT as PRIOR, restore
from run_innovations import KEYS, write
from sequence_model import UNIT, low, synthesize
from train_joint_lead import JointPanel
from train_lead_transition import Issued
from train_prefix import COMPRESS, configure
from train_residual_motion import HERE, LAGS, differences

OUT=HERE/"probe"
ARMS=("instantaneous","aligned","wrong_time","wrong_space")


@torch.no_grad()
def panel(seed,name,bundle,model):
    p=JointPanel(name,seed)
    p.prepare(bundle)
    corrector=p.issue(model,"free")
    p.target()
    return p,(low(corrector),low(p.b),low(p.h),low(p.x)),corrector


def design(issued,lag):
    wide,native,history,past=issued
    q,n,h=[v[:,:,lag:] for v in issued[:3]]
    obs0=past[:,:,-1:].expand_as(q)
    obs4=past[:,:,-5:-4].expand_as(q)
    frames=q.shape[2]
    lead=q.new_tensor(range(lag+1,21))[None,None,:,None,None].expand(
        len(q),1,frames,*q.shape[-2:])/20
    core=torch.cat((q,q-obs0,q-h,q-n,n-h,obs0-obs4),1)
    basic=torch.cat(((core/UNIT).asinh(),lead),1)
    a,b,c=(differences(v,lag)/UNIT for v in (wide,native,history))
    timing=torch.cat((a,b,c,a-c,b-c),1).asinh()
    return dict(instantaneous=basic,aligned=torch.cat((basic,timing),1),
                wrong_time=torch.cat((basic,timing.roll(5,dims=2)),1),
                wrong_space=torch.cat((basic,timing.roll(11,dims=-1)),1))


def flatten(q):
    return q.permute(0,2,3,4,1).reshape(-1,q.shape[1])


def fit_ridge(features,residual):
    x,y=flatten(features),flatten(residual)
    mean=x.mean(0)
    scale=x.std(0).clamp_min(0.001)
    center=y.mean(0)
    xp=((x-mean)/scale).double()
    yp=(y-center).double()
    gram=(xp.T@xp)/len(xp)
    rhs=(xp.T@yp)/len(xp)
    beta=torch.linalg.solve(gram+0.05*torch.eye(xp.shape[1],device=xp.device,dtype=xp.dtype),rhs)
    return mean,scale,center,beta.float()


def estimate(features,m):
    mean,scale,center,beta=m
    x=flatten(features)
    result=(x-mean)/scale@beta+center
    b,_,t,h,w=features.shape
    return result.reshape(b,t,h,w,2).permute(0,4,1,2,3)


def score(meta,estimate,actual,lag,arm):
    axes=(1,3,4)
    mse=(estimate-actual).square().mean(axes)
    zero=actual.square().mean(axes)
    energy=estimate.square().mean(axes)
    dot=(estimate*actual).mean(axes)
    cos=dot/(zero*energy).clamp_min(1e-20).sqrt()
    table=[]
    for j in range(actual.shape[2]):
        data=torch.stack((mse[:,j],zero[:,j],energy[:,j],dot[:,j],cos[:,j]),1).cpu().numpy()
        table.append(meta.assign(lead=lag+j+1,lag=lag,arm=arm,mse=data[:,0],zero_mse=data[:,1],
                                 energy=data[:,2],dot=data[:,3],cosine=data[:,4]))
    return pd.concat(table,ignore_index=True)


@torch.no_grad()
def main(seeds):
    configure()
    OUT.mkdir(exist_ok=True)
    out=[]
    bands=[]
    for seed in seeds:
        bundle=Issued(seed)
        free=restore(seed,("free",))["free"]
        fit,x,_=panel(seed,"fit",bundle,free)
        evals=[panel(seed,k,bundle,free) for k in ("source_held","registered_replay")]
        for lag in LAGS:
            current=design(x,lag)
            left=low(fit.truth)-x[0]
            truth=differences(left,lag)
            earlier=torch.cat((current["aligned"],left[:,:,:-lag]/UNIT),1)
            for rate in (1,2):
                mask=fit.rates.eq(rate)
                models={k:fit_ridge(z[mask],truth[mask]) for k,z in current.items()}
                observed_past=fit_ridge(earlier[mask],truth[mask])
                for p,issued,physical in evals:
                    sub=p.rates.eq(rate)
                    subcpu=sub.cpu().numpy()
                    d=design(tuple(v[sub] for v in issued),lag)
                    remaining=low(p.truth[sub])-issued[0][sub]
                    target=differences(remaining,lag)
                    meta=p.idx.loc[subcpu,list(KEYS)]
                    for arm in ARMS:
                        out.append(score(meta,estimate(d[arm],models[arm]),target,lag,arm).assign(seed=seed))
                    # Diagnostic only: this fitted probe sees earlier true future residuals.
                    oracle=torch.cat((d["aligned"],remaining[:,:,:-lag]/UNIT),1)
                    out.append(score(meta,estimate(oracle,observed_past),target,lag,"earlier_true_diagnostic").assign(seed=seed))
                    error=p.truth[sub]-physical[sub]
                    total=differences(error,lag)
                    smooth=synthesize(low(total))
                    support=total-smooth
                    axis=(1,3,4)
                    values=torch.stack((total.square().mean(axis),smooth.square().mean(axis),
                                        support.square().mean(axis)),dim=2).cpu().numpy()
                    for j in range(values.shape[1]):
                        z=values[:,j]
                        bands.append(meta.assign(seed=seed,lag=lag,lead=lag+j+1,
                                                 whole=z[:,0],low=z[:,1],detail=z[:,2]))
    raw=OUT/"conditional_leads.csv.gz"
    t=pd.concat(out,ignore_index=True)
    t.to_csv(raw,index=False,compression=COMPRESS)
    groups=["panel","lag","arm"]
    mean=t.groupby([*groups,"file"])[["mse","zero_mse","energy","dot","cosine"]].mean()
    mean=mean.groupby(level=groups).mean().reset_index()
    mean["gain"]=100*(1-mean.mse/mean.zero_mse)
    summary=OUT/"summary.csv"
    mean.to_csv(summary,index=False)
    raw_bands=OUT/"bands.csv.gz"
    b=pd.concat(bands,ignore_index=True)
    assert ((b.low+b.detail-b.whole).abs()<1e-8).all()
    b.to_csv(raw_bands,index=False,compression=COMPRESS)
    band_cols=["panel","lag"]
    group=b.groupby([*band_cols,"file"])[["whole","low","detail"]].mean().groupby(level=band_cols).mean()
    group=group.assign(detail_fraction=group.detail/group.whole)
    band_summary=OUT/"band_summary.csv"
    group.to_csv(band_summary)
    write(OUT/"receipt.json",dict(code=digest(Path(__file__)),seeds=seeds,
          frozen={str(s):digest(PRIOR/str(s)/"freeze.json") for s in seeds},raw=digest(raw),summary=digest(summary),
          raw_bands=digest(raw_bands),band_summary=digest(band_summary),
          new_native_denoises=0,independent_confirmation_opened=0))
    print(mean.round(5).to_string(index=False),flush=True)
    print(group.round(5).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=list(SEEDS))
    main(p.parse_args().seeds)
