"""Test whether real error phase from a past window predicts phase on a later native history."""
import argparse

import pandas as pd
import torch
import torch.nn.functional as F

from .residual_quadrature_data import R,TAG,carrier,data


@torch.inference_mode()
def moments(d,tile):
    buf=[[],[],[],[]]
    align=[[],[],[]]
    for start in range(0,len(d["x"]),3):
        q,p=d["wave"][start:start+3].flatten(0,1).float().unbind(1)
        y=d["truth"][start:start+3].flatten(0,1).float()
        n=len(y)//10
        u,v=carrier(q,p)
        def pool(w):
            return F.avg_pool2d(w.mean(2),tile).unflatten(0,(n,10)).double()
        a,b,c=(pool(z) for z in (u.square(),u*v,v.square()))
        h,j=(pool(z*y) for z in (u,v))
        tm=torch.stack((a,b,b,c),-1).unflatten(-1,(2,2))
        rhs=torch.stack((h,j),-1)
        mat=tm+(.05+.04*(a+c))[...,None,None]*torch.eye(2,device=tm.device)
        coef=torch.linalg.solve(mat,rhs).clamp(-1,1)
        for out,val in zip(buf,(pool(y.square()),tm,rhs,coef)):
            out.append(val)
        h,l=(z.unflatten(0,(n,10)) for z in (u,v))
        for j in (1,2,3):
            r=h[:,j:]*h[:,:-j]+l[:,j:]*l[:,:-j]
            i=h[:,j:]*l[:,:-j]-l[:,j:]*h[:,:-j]
            uv=torch.stack([F.avg_pool2d(z.mean(3).flatten(0,1),tile).unflatten(0,(n,10-j)) for z in (r,i)],-1).double()
            magn=uv.square().sum(-1,keepdim=True).sqrt()
            direction=uv/magn.clamp_min(1.e-15)
            flat=torch.zeros_like(direction);flat[...,0]=1
            align[j-1].append(torch.where(magn>1.e-6,direction,flat))
    return [torch.cat(v) for v in buf], [torch.cat(z) for z in align]


def solve(d,ep,lag,phase,parent):
    _,mat,rhs,_=d
    if not phase:
        mat,rhs,parent=mat[..., :1,:1],rhs[..., :1],parent[..., :1]
    base=parent.flatten(0,1)
    target=rhs[:,lag:].flatten(0,1)
    gram=mat[:,lag:].flatten(0,1)
    # Equal Re weighting on source records. Optimize actual signed correction utility.
    counts=[sum(k[2]==x[2] for k in ep) for x in ep]
    w=torch.tensor([1/n for n in counts],device=parent.device,dtype=parent.dtype).repeat_interleave(10-lag)
    results=[]
    for v in range(2):
        z=base[:,v].reshape(len(base),-1,base.size(-1))
        q=target[:,v].reshape_as(z)
        r=gram[:,v].reshape(*z.shape[:2],z.size(-1),z.size(-1))
        # State ordering for each output feature is the source coefficient index.
        g=torch.einsum("bsj,bsk,bsqr,b->jqkr",z,z,r,w).flatten(0,1).flatten(1,2)
        b=torch.einsum("bsj,bsq,b->jq",z,q,w).flatten()
        ridge=.01*g.diag().mean().clamp_min(1.e-12)
        result=torch.linalg.solve(g+ridge*torch.eye(len(b),device=g.device),b).reshape(z.size(-1),z.size(-1))
        results.append(result)
    return torch.stack(results)


def rebase(coef,clock,mode):
    if mode=="direct":return coef
    ar,ai=coef.unbind(-1)
    r,i=clock.unbind(-1)
    if mode=="opposite":i=-i
    return torch.stack((ar*r-ai*i,ar*i+ai*r),-1)


def evaluate(seed,tile,train,dev,c0,c1):
    tr,train_clock=train
    vals,clock=dev
    base,mat,rhs,coef=vals
    partners={}
    for i,(f,o,c) in enumerate(c1):
        partners.setdefault(f,[]).append(i)
    perm=torch.empty(len(c1),dtype=torch.long,device=coef.device)
    for ids in partners.values():
        assert len(ids)==2
        perm[ids]=torch.tensor(ids[::-1],device=coef.device)
    rows=[]
    for lag in (1,2,3):
        values={}
        modes=[("amplitude","direct"),("phase","direct"),("phase","rebase"),("phase","opposite")]
        for kind,mode in modes:
            train_parent=rebase(tr[3][:,:-lag],train_clock[lag-1],mode)
            w=solve(tr,c0,lag,kind=="phase",train_parent)
            for partner in ("correct","other_start"):
                parent=coef if partner=="correct" else coef[perm]
                parent=rebase(parent[:,:-lag],clock[lag-1],mode)[...,:w.size(1)]
                read=torch.einsum("btchwj,cjq->btchwq",parent,w).clamp(-1,1)
                if kind=="amplitude":read=torch.cat((read,torch.zeros_like(read)),dim=-1)
                ans=2*(rhs[:,lag:]*read).sum(-1)-torch.einsum("...i,...ij,...j->...",read,mat[:,lag:],read)
                values[(kind,mode,partner)]=ans.mean((2,3,4))
        for (arm,mode,condition),result in values.items():
            for x,(f,o,re),m in zip(result.tolist(),c1,base[:,lag:].mean((2,3,4)).tolist()):
                for j,(gain,den) in enumerate(zip(x,m)):
                    rows.append(dict(seed=seed,file=f,origin=o,condition=re,arm=arm,rotation=mode,pair=condition,t=(j+lag)*20,tile=tile,
                                     lag=lag,base=den,gain=gain))
    return pd.DataFrame(rows)


def summary(results):
    rows=[]
    for (seed,tile,lag,arm,mode,pair),series in results.groupby(["seed","tile","lag","arm","rotation","pair"]):
        m=series.groupby(["condition","file"])[["base","gain"]].mean().groupby(level=0).mean()
        for c,v in [("equal_Re",m.mean()),*m.iterrows()]:
            rows.append(dict(seed=seed,tile=tile,lag=lag,arm=arm,rotation=mode,pair=pair,condition=c,gain_pct=100*v.gain/v.base))
    return pd.DataFrame(rows)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser();p.add_argument("--seeds",type=int,nargs="+",default=[42,7]);a=p.parse_args()
    result=[]
    for seed in a.seeds:
        tr,dev=(data(k,seed) for k in ("fit","dev"))
        for tile in (4,8):
            result.append(evaluate(seed,tile,moments(tr,tile),moments(dev,tile),tr["config"]["cases"],dev["config"]["cases"]))
    d=pd.concat(result);d.to_csv(R/f"{TAG}_memory.csv.gz",index=False)
    s=summary(d);s.to_csv(R/f"{TAG}_memory_summary.csv",index=False)
    print(s.query('tile==4 and condition=="equal_Re"').round(4).to_string(index=False))
