"""Test whether legal local phase cues predict signed velocity-residual changes."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from flow import Native
from .data import Episodes, ROOT, groups
from .matched_full_score import load
from .simple_res_dynamics import SCALE

TAG="residual_transport_basis"
R=ROOT/"results"
LAG=4
ARMS=("ordered","reversed_history","raw_only")
FIELDS=("base","gain","base_wave","gain_wave","base_change","gain_change")


def rotate(x):
    return torch.stack((-x[:,1],x[:,0]),dim=1)


def previous_increment(h):
    offsets=(torch.arange(h.shape[2],device=h.device)-LAG).clamp_min(0)
    return h-h.index_select(2,offsets)


def features(history, raw, correction, arm):
    timeline=torch.cat((history,raw),2)
    motion=raw-timeline[:,:,20-LAG:40-LAG]
    previous=previous_increment(history)
    if arm=="reversed_history":
        previous=previous.flip(2)
    if arm=="raw_only":
        # Use an equally sized feature family derived from the current generated block.
        previous=previous_increment(raw)
    power=(motion.square().sum(1,keepdim=True)*previous.square().sum(1,keepdim=True)).sqrt()+.02*SCALE**2
    dot=(motion*previous).sum(1,keepdim=True)/power
    cross=(rotate(motion)*previous).sum(1,keepdim=True)/power
    deviation=motion-previous
    reference=.4*(raw[:,:,:16]-history[:,:,:16]).mean(2,keepdim=True).expand_as(raw)
    return torch.stack((correction/SCALE, reference/SCALE, motion/SCALE,
                        (dot*deviation)/SCALE,(cross*rotate(deviation))/SCALE),dim=2)


def temporal_change(v):
    return v[:,:,:,LAG:]-v[:,:,:,:-LAG]


def centered(v):
    return v-v.mean(3,keepdim=True)


def moments(v):
    z=v.to(torch.float64).flatten(3)
    return (z@z.mT)/z.shape[-1]


@torch.inference_mode()
def gather(native, arm_name, seed, role):
    ds=Episodes("dipred",role)
    model,digest,_=load(native,arm_name,seed)
    rows=ds.cases(200,role,seed)
    table=[]
    mats=[]
    trace=[]

    def count(_,args):
        if not trace:
            assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))

    hook=native.net.net.register_forward_pre_hook(count)
    try:
        for batch in groups(rows,4):
            y=ds.load(batch,200)
            h=y[:,:,:20].contiguous()
            ctx=model.prepare(h)
            for t in range(0,200,20):
                trace.clear()
                p,a,c=model.issue(native,ctx,h,t)
                assert trace==[99,66,33,0]
                q=(p+a+c).contiguous()
                if t:
                    target=((y[:,:,20+t:40+t]-q)/SCALE).unsqueeze(2)
                    for arm in ARMS:
                        x=features(h,p,a+c,arm)
                        v=torch.cat((x,target),dim=2)
                        mats.append(torch.stack([moments(f) for f in (v,centered(v),temporal_change(v))],dim=1).cpu().numpy())
                        table.extend(dict(seed=seed,mode=arm,t=t,file=r["file"],condition=r["re"],origin=r["start"],
                                          parent_sha256=digest,role=role) for r in batch)
                h=q
    finally:
        hook.remove()
    return pd.DataFrame(table),np.concatenate(mats),len(rows)*10*4


def fit(rows, covariance, loss):
    values=[]
    for mode,d in rows.groupby("mode"):
        # Equal weight per Re and file. The same loss and coefficient budget apply to every arm.
        mass=1/(d.groupby("condition")["file"].transform("nunique")*d.groupby("file").file.transform("size")*
                d.condition.nunique())
        fit=np.einsum("n,nscef->scef",mass.to_numpy(),covariance[d.index])
        k=(fit[0]+fit[2])*.5 if loss=="joint" else fit[0]
        xx=k[:,:-1,:-1]
        cross=k[:,:-1,-1]
        diag=np.maximum(xx.diagonal(axis1=-2,axis2=-1),1.e-7)
        regular=.075*diag[:,:,None]*np.eye(xx.shape[-1])+1.e-6*np.eye(xx.shape[-1])
        coefficient=np.linalg.solve(xx+regular,cross[:,:,None]).squeeze(-1)
        values.append((mode,coefficient))
    return dict(values)


def assess(rows,cov,filters,loss):
    scored=[]
    for mode,d in rows.groupby("mode"):
        q=cov[d.index]
        w=filters[mode]
        x=q[...,:-1,:-1]
        y=q[...,:-1,-1]
        base=q[...,-1,-1].mean(axis=2)
        dot=np.einsum("nsci,ci->ns",y,w)/2
        norm=np.einsum("nscij,ci,cj->ns",x,w,w)/2
        gain=2*dot-norm
        row=d.assign(loss=loss)
        for i in range(3):
            row[FIELDS[2*i]]=base[:,i]
            row[FIELDS[2*i+1]]=gain[:,i]
        scored.append(row)
    return pd.concat(scored)


def summary(data):
    report=[]
    for (seed,role,mode,loss),stack in data.groupby(["seed","role","mode","loss"]):
        for lo,hi in ((21,40),(21,200),(161,200)):
            d=stack[(stack.t>=lo-1)&(stack.t<hi)].groupby(["condition","file"])[list(FIELDS)].mean().groupby(level=0).mean()
            for re,v in [("equal_Re",d.mean()),*d.iterrows()]:
                report.append(dict(seed=seed,role=role,mode=mode,loss=loss,condition=re,lo=lo,hi=hi,
                                   gain_pct=100*v.gain/v.base,
                                   wave_pp=100*v.gain_wave/v.base,
                                   change_gain_pct=100*v.gain_change/v.base_change))
    result=pd.DataFrame(report)
    result.to_csv(R/f"{TAG}_summary.csv",index=False)
    print(result.query('role=="dev" and condition=="equal_Re" and lo==21 and hi==200')
          .round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=(42,7))
    a=p.parse_args()
    native=Native()
    results=[]
    meta=[]
    for seed in a.seeds:
        fit_rows,fit_cov,calls=gather(native,"independent",seed,"fit")
        dev_rows,dev_cov,dcalls=gather(native,"independent",seed,"dev")
        assert not set(fit_rows.file)&set(dev_rows.file)
        for loss in ("field","joint"):
            w=fit(fit_rows,fit_cov,loss)
            results.extend((assess(fit_rows,fit_cov,w,loss),assess(dev_rows,dev_cov,w,loss)))
        meta.append(dict(seed=seed,source_calls=calls,dev_calls=dcalls,model_sha256=fit_rows.parent_sha256.iloc[0]))
        print(seed,calls,dcalls,flush=True)
    rows=pd.concat(results,ignore_index=True)
    rows.to_csv(R/f"{TAG}_files.csv.gz",index=False)
    (R/f"{TAG}_calls.json").write_text(json.dumps(meta,indent=2)+"\n")
    summary(rows)
