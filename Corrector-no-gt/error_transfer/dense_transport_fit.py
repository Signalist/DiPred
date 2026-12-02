"""Estimate signed message gains on all source release phases and check condition-wise direct risk."""
import argparse
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch

from .data import Episodes, ROOT, groups
from .metrics import record
from .motion_likelihood import MotionDistribution
from .probability_transport import wave
from wake_audit.evaluate import configure

def full_cases(data,horizon):
    return [dict(r,start=s) for r in data.rows for s in range(0,r["frames"]-20-horizon+1,20)]


@torch.inference_mode()
def collect(mode):
    ds=Episodes("dipred","fit")
    rows=full_cases(ds,200)
    model=MotionDistribution(mode)
    order={r["file"]:i for i,r in enumerate(ds.rows)}
    # Stratify by starting phase modulo forty, file, velocity and lead group.
    shape=(2,len(order),2,2)
    xx=torch.zeros(*shape,3,3,device="cuda",dtype=torch.float64)
    xy=torch.zeros(*shape,3,device="cuda",dtype=torch.float64)
    mse=torch.zeros(*shape,device="cuda",dtype=torch.float64)
    ns=torch.zeros(*shape,device="cuda",dtype=torch.float64)
    start=time.perf_counter()
    for batch in groups(rows,8):
        s=ds.load(batch,200)
        x=s[:,:,:20].contiguous()
        model.begin(x,200,[r["group"] for r in batch])
        for t in range(0,200,20):
            v,p,feat,_=model.step(t,None)
            if not t:continue
            yy=s[:,:,20+t:40+t]-p
            phase=int(t>=60)
            f=yy.new_zeros(len(p),2,20,32,64,3) if feat is None else feat[0]
            f=f.flatten(2,-2)
            gram=f.transpose(2,3)@f
            rhs=(f.transpose(2,3)@wave(yy).flatten(2).unsqueeze(-1)).squeeze(-1)
            norm=yy.square().sum((2,3,4))
            for j,row in enumerate(batch):
                key=(row["start"]//20%2,order[row["file"]],slice(None),phase)
                xx[key]+=gram[j]
                xy[key]+=rhs[j]
                mse[key]+=norm[j]
                ns[key]+=yy[0,0].numel()
    path=ROOT/"weights"/f"dense_motion_moments_{mode}.pt"
    torch.save(dict(xx=xx.cpu(),xy=xy.cpu(),mse=mse.cpu(),ns=ns.cpu(),rows=ds.rows,origins=len(rows),
                    seconds=time.perf_counter()-start),path)
    print("dense common histories",mode,len(rows),round(time.perf_counter()-start,1),flush=True)


def matrices(x,y,e,n,files):
    sizes=n[files].sum(0)
    # Convert each channel/phase block to its contribution to complete physical risk.
    # Each disjoint lead phase contributes in proportion to its number of frames.
    total=max(sizes.sum(),1.)
    blocks=x[files].sum(0).reshape(4,3,3)/total
    gram=np.zeros((12,12))
    for i,m in enumerate(blocks):gram[3*i:3*i+3,3*i:3*i+3]=m
    return gram,y[files].sum(0).reshape(12)/total,e[files].sum()/total


def solve(mode):
    packed=torch.load(ROOT/"weights"/f"dense_motion_moments_{mode}.pt",map_location="cpu")
    laws={}
    diagnostics={}
    regimes=sorted({r["re"] for r in packed["rows"]})
    for split,index in (("even",[0]),("odd",[1]),("all",[0,1])):
        x,y,e,n=[packed[k][index].sum(0).numpy() for k in ("xx","xy","mse","ns")]
        group=[]
        folds=[]
        for re in regimes:
            ids=[i for i,r in enumerate(packed["rows"]) if r["re"]==re]
            group.append(matrices(x,y,e,n,ids))
            folds.extend(matrices(x,y,e,n,subset) for subset in (ids[::2],ids[1::2]) if subset)
        gx,gy,ge=map(np.stack,zip(*group))
        gram,rhs=gx.mean(0),gy.mean(0)
        d=gram.diagonal()
        L=gram+np.diag(.15*d+.01*max(d.mean(),1e-16)+1e-16)
        factor=ge.mean()
        def obj(w):return 1e4*(w@L@w-2*rhs@w)/factor
        def grad(w):return 2e4*(L@w-rhs)/factor
        plain=np.linalg.solve(L,rhs)
        mx,my,me=map(np.stack,zip(*folds))
        def safe(w):
            return 1e4*(2*my@w-np.einsum("i,gij,j->g",w,mx,w))/me
        def jac(w):return 2e4*(my-mx@w)/me[:,None]
        result=minimize(obj,np.zeros(12),jac=grad,constraints=[dict(type="ineq",fun=safe,jac=jac)],
                        method="SLSQP",options=dict(maxiter=500,ftol=1e-11))
        if not result.success and np.linalg.norm(result.x)>1.e-5:raise RuntimeError(result.message)
        if safe(result.x).min() < -5e-6:raise RuntimeError("violated direct-risk constraint on source folds")
        for key,w in (("pooled",plain),("robust",result.x)):
            name=split+"_"+key
            laws[name]=torch.as_tensor(w.reshape(2,2,3),dtype=torch.float32)
            diagnostics[name]=dict(norm=float(np.linalg.norm(w)),group_mse_gain_pct=(safe(w)/100).tolist(),objective=obj(w))
    path=ROOT/"weights"/f"dense_motion_{mode}.pt"
    torch.save(dict(source_files=[r["file"] for r in packed["rows"]],w=laws,source=diagnostics,mode=mode),path)
    print("dense rules",mode,{k:round(v["norm"],5) for k,v in diagnostics.items()},flush=True)


@torch.inference_mode()
def score(mode,horizon):
    data=Episodes("dipred","dev")
    cases=data.cases(horizon,"dev")
    model=MotionDistribution(mode)
    weights=torch.load(ROOT/"weights"/f"dense_motion_{mode}.pt",map_location="cuda")["w"]
    for rule,w in weights.items():
        out=[]
        for batch in groups(cases,4):
            s=data.load(batch,horizon)
            x=s[:,:,:20].contiguous()
            model.begin(x,horizon,None)
            for t in range(0,horizon,20):
                v,p,_,frac=model.step(t,w)
                y=s[:,:,20+t:40+t]
                record(out,"single_diffusion",42,"dev",rule,batch,t,v,y)
                for i,row in enumerate(out[-len(batch):]):
                    d=v[i]-p[i]
                    row.update(signed_work=float((d*(y[i]-p[i])).mean()),increment_energy=float(d.square().mean()),
                               valid_area=float(frac[i]),conditional_base_mse=float((y[i]-p[i]).square().mean()))
        f=pd.DataFrame(out)
        f.to_csv(ROOT/"results/matched"/f"dense_motion_dev_{horizon}_{mode}_{rule}.csv.gz",index=False)
        f["direct"]=2*f.signed_work-f.increment_energy
        metric=f[(f.t>0)&(f.t<200)].groupby(["condition","file"])[["mse","direct"]].mean().groupby("condition").mean().mean()
        print(mode,rule,metric.to_dict(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("collect","solve","score"))
    p.add_argument("--mode",choices=("learned","uniform","reset","relabel"),default="learned")
    p.add_argument("--horizon",type=int,default=200)
    a=p.parse_args()
    configure("cuda")
    if a.task=="collect":collect(a.mode)
    elif a.task=="solve":solve(a.mode)
    else:score(a.mode,a.horizon)
