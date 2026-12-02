"""Identify transportable error directions from out-of-fit, single-path measurements."""
import argparse
import time

import pandas as pd
import torch

from .data import ROOT
from .latent_error_observer import RANK, collect, make_basis, matrix, prepare, transitions, ridge
from wake_audit.evaluate import configure

MODES=("joint","no_memory","single_frame","unordered","diagonal")
RANKS=(0,1,3,6,12)


def forecast_inputs(source,cal,dev):
    basis=make_basis(source)
    projections={}
    src,inputs=prepare(source,basis,projections)
    counts=pd.Series([a["row"]["re"] for a in source]).value_counts()
    w=src.new_tensor([1/counts[r["row"]["re"]] for r in source])
    transition=transitions(src,w)
    # Fit two observers on the same measured residuals with equal feature dimensions.
    weights={k:ridge(v.flatten(0,1),src.flatten(0,1),w[:,None].expand(-1,src.size(1)).flatten(),.4) for k,v in inputs.items()}
    def observations(raw):
        y,x=prepare(raw,basis,projections)
        y=y.reshape(len(raw),10,4,RANK)
        observed={k:(v@weights[k]).reshape_as(y) for k,v in x.items()}
        return y,observed
    return basis,projections,transition,weights,observations(cal),observations(dev)


def centered(z):
    return z-z.mean(-2,keepdim=True)


def advance(last,a,mode):
    state=last@a[1]
    future=[state]
    for _ in range(3):
        state=state@a[0]
        future.append(state)
    prior=centered(torch.stack(future,1))
    return prior*0 if mode=="no_memory" else prior


def estimate(obs,prior,mode,k):
    diffs=[centered(o)-prior for o in obs]
    if mode=="unordered":diffs=[d.sort(1).values for d in diffs]
    if mode in ("single_frame","diagonal"):
        z=torch.cat(diffs,-1)
        out=torch.einsum("bhi,hij->bhj",z,k)
    else:
        z=torch.cat([d.flatten(1) for d in diffs],-1)
        out=(z@k).reshape_as(prior)
    return prior+centered(out),z


def empty(y,mode,nobs):
    if mode in ("single_frame","diagonal"):return y.new_zeros(4,nobs*RANK,RANK)
    return y.new_zeros(nobs*4*RANK,4*RANK)


def simulate(y,measure,a,mode,k):
    last=torch.zeros_like(y[:,0,-1])
    estimates=[]
    ins=[]
    targets=[]
    for j in range(y.size(1)):
        prior=advance(last,a,mode)
        out,design=estimate([v[:,j] for v in measure],prior,mode,k)
        last=out[:,-1]
        estimates.append(out)
        ins.append(design)
        targets.append(y[:,j]-prior)
    return torch.stack(estimates,1),torch.stack(ins,1),torch.stack(targets,1)


def low_rank(x,y,mass,rank):
    if rank==0:return x.new_zeros(x.size(-1),y.size(-1))
    # Whiten the (regularized) observation geometry before truncation. The
    # retained modes minimize signed residual-prediction loss in this metric.
    g=(x.T*mass)@x
    d=g.diagonal()
    root=torch.linalg.cholesky(g+torch.diag(.7*d+.04*d.mean()+1e-8))
    cross=(x.T*mass)@y
    whitened=torch.linalg.solve_triangular(root,cross,upper=False) if hasattr(torch.linalg,"solve_triangular") else torch.triangular_solve(cross,root,upper=False)[0]
    u,s,vh=torch.linalg.svd(whitened,full_matrices=False)
    q=(u[:,:rank]*s[:rank])@vh[:rank]
    return torch.linalg.solve(root.T,q)


def fit(y,measure,a,weight,mode,rank):
    k=empty(y,mode,len(measure))
    for _ in range(2):
        _,z,target=simulate(y,measure,a,mode,k)
        w=weight[:,None].expand(-1,y.size(1)).flatten()
        if mode in ("single_frame","diagonal"):
            if mode=="single_frame":
                k=torch.stack([low_rank(z[:,:,j].flatten(0,1),target[:,:,j].flatten(0,1),w,rank) for j in range(4)])
            else:
                # Same signed mode and physical lead only. Keep one fitted
                # scalar per sensor and coefficient. Rank zero disables messages.
                local=[]
                for j in range(4):
                    x=z[:,:,j].reshape(-1,len(measure),RANK)
                    yj=target[:,:,j].flatten(0,1)
                    g=torch.stack([ridge(x[:,:,i],yj[:,i:i+1],w,.7)[:,0] for i in range(RANK)],-1)
                    local.append(torch.cat([v.diag() for v in g],0)*int(rank>0))
                k=torch.stack(local)
        else:k=low_rank(z.flatten(0,1),target.flatten(2).flatten(0,1),w,rank)
    return k


def physical_weight(raw,y):
    counts=pd.Series([v["row"]["re"] for v in raw]).value_counts()
    return y.new_tensor([float(v["scale"])**2/counts[v["row"]["re"]] for v in raw])


def choose(y,obs,a,raw,mode):
    regimes=sorted({v["row"]["re"] for v in raw})
    totals=[]
    for rank in (RANKS if mode!="diagonal" else (0,1)):
        losses=[]
        for re in regimes:
            idx=[i for i,v in enumerate(raw) if v["row"]["re"]!=re]
            held=[i for i,v in enumerate(raw) if v["row"]["re"]==re]
            weight=physical_weight([raw[i] for i in idx],y)
            k=fit(y[idx],[v[idx] for v in obs],a,weight,mode,rank)
            val=simulate(y[held],[v[held] for v in obs],a,mode,k)[0][:,1:]
            target=y[held,1:]
            weight=physical_weight([raw[i] for i in held],y)
            risk=((val.square()-2*val*target).mean((1,2,3))*weight).sum()
            losses.append(float(risk))
        totals.append((sum(losses)/len(losses),rank))
    _,rank=min(totals)
    return rank,totals,fit(y,obs,a,physical_weight(raw,y),mode,rank)


def probe(seed):
    start=time.perf_counter()
    source=collect("fit",seed)
    re=sorted({r["row"]["re"] for r in source})
    calibration=set(re[1::3])
    train=[r for r in source if r["row"]["re"] not in calibration]
    cal=[r for r in source if r["row"]["re"] in calibration]
    dev=collect("dev",seed)
    basis,proj,a,base,(y,cs),(truth,ds)=forecast_inputs(train,cal,dev)
    mass=matrix(dev,"scale")[:,None]**2/(2*16*32)
    base_mse=matrix(dev,"mse")
    saved={}
    out=[]
    for name,which in (("field",["field"]),("mid",["mid"]),("both",["field","mid"])):
        for mode in MODES:
            rank,risk,k=choose(y,[cs[s] for s in which],a,cal,mode)
            estimate=simulate(truth,[ds[s] for s in which],a,mode,k)[0]
            estimate[:,0]=0.
            power=estimate.square().sum(-1).mean(-1)*mass
            work=(estimate*truth).sum(-1).mean(-1)*mass
            scores=base_mse+power-2*work
            for i,r in enumerate(dev):
                for j in range(10):
                    out.append(dict(file=r["row"]["file"],origin=r["row"]["start"],condition=r["row"]["re"],t=20*j,
                                    observation=name,mode=mode,rank=rank,base_mse=float(base_mse[i,j]),mse=float(scores[i,j]),
                                    signed_work=float(work[i,j]),increment_energy=float(power[i,j])))
            saved[name,mode]=dict(rank=rank,calibration_cv=risk,k=k.cpu())
    torch.save(dict(weights=saved,basis=basis.cpu(),transition=[v.cpu() for v in a],
                    projection={k:[v.cpu() for v in vs] for k,vs in proj.items()},observer={k:v.cpu() for k,v in base.items()},
                    training=sorted({r["row"]["file"] for r in train}),calibration=sorted({r["row"]["file"] for r in cal}),
                    seed=seed,seconds=time.perf_counter()-start),ROOT/"weights"/f"observable_subspace_s{seed}.pt")
    df=pd.DataFrame(out)
    df.to_csv(ROOT/"results/matched"/f"observable_subspace_dev_s{seed}.csv.gz",index=False)
    s=df[df.t>0].groupby(["observation","mode","rank","condition","file"])[["base_mse","mse"]].mean()
    m=s.groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,2]).mean()
    print((100*(1-m.mse/m.base_mse)).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    configure("cuda")
    probe(args.seed)
