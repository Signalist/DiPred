"""Source-only selection. Conditions are equal-weight; windows within a file share its identity."""
import json
import time
import itertools
import numpy as np
import pandas as pd
import torch
from complement.data import cases,read
from reliability.backbone import configure
from .engines import ROOT,Suite,linear_features,unit
from .local import prefix_dmd,harmonic
from .analogs import correction

OUT=ROOT/'results'

def loss(v,y):
    z=(v-y).square().mean((1,3,4))
    return .5*(z[:,:200].mean(1)+z[:,160:200].mean(1))

def configs():
    for rank in (2,4,8):
        yield 'dmd',dict(rank=rank,unitary=True,regularization=0)
        for reg in (.0001,.01,.1):yield 'dmd',dict(rank=rank,unitary=False,regularization=reg)
    for reg,dec in itertools.product((.001,.01,.1),(0,40,160)):
        yield 'harmonic',dict(regularization=reg,decay=dec)
    for gain,dec in itertools.product((0,.5,1),(0,80,320)):
        if gain or not dec:yield 'anchor',dict(gain=gain,decay=dec)

def batches(rows,n):
    for i in range(0,len(rows),n):yield rows[i:i+n]

@torch.inference_mode()
def train():
    configure();start=time.perf_counter();suite=Suite(cfg={});cand=list(configs());book=[]
    dev=cases('forced_dev')
    for group in batches(dev,4):
        x=read(group,0,20);y=read(group,20,200);q=suite.query(x,200)
        for mode,c in cand:
            v=correction(q,**c) if mode=='anchor' else (prefix_dmd(x,200,**c) if mode=='dmd' else harmonic(x,200,**c))
            for r,err in zip(group,loss(v,y).tolist()):
                book.append(dict(family=mode,config=json.dumps(c,sort_keys=True),file=r['file'],re=r['re'],start=r['start'],loss=err))
    score=pd.DataFrame(book)
    by=score.groupby(['family','config','re']).loss.mean().groupby(level=['family','config']).mean()
    chosen={k:json.loads(by.loc[k].idxmin()) for k in ('dmd','harmonic','anchor')}
    chosen['local_family']=min(('dmd','harmonic'),key=lambda k:by.loc[k].min())
    # Shared POD coordinates; supervision is y-R at exactly the retrieved, leave-Re-out reference.
    data={}
    for role,rows in [('fit',cases('forced_fit','train')),('dev',dev)]:
        fs=[];ts=[];loss0=[];ids=[]
        for group in batches(rows,4):
            x=read(group,0,20);y=read(group,20,1200);sc=unit(x);u=suite.pod()
            r=suite.query(x,1200,[z['file'] for z in group] if role=='fit' else None)[0]
            fs.append(linear_features(x,r,u,sc).cpu())
            tar=(y-r).transpose(1,2).flatten(2) @ u/(64*sc[:,None,None])
            ts.append(tar.reshape(len(x),60,20,-1).mean(2).cpu())
            loss0.append((y-r).square().reshape(len(x),2,60,20,32,64).mean((1,3,4,5)).cpu())
            ids.extend((z['re'],z['file'],z['start'],float(s)) for z,s in zip(group,sc))
        data[role]=(torch.cat(fs).double(),torch.cat(ts).double(),torch.cat(loss0).double(),ids)
    X,T,_,ids=data['fit'];vx,vt,vl,vid=data['dev']
    groups=np.array([r[0] for r in ids]);w=torch.tensor([1/(len(set(groups))*sum(groups==g)) for g in groups],dtype=torch.float64)
    mean=(w[:,None,None]*X).sum(0);sd=(w[:,None,None]*(X-mean).square()).sum(0).sqrt().clamp_min(1.e-6)
    def design(x):
        z=((x-mean)/sd).clamp(-4,4)
        return torch.cat((torch.ones_like(z[:,:,:1]),z),2)
    x=design(X);v=design(vx);lim=torch.quantile(T.abs(),.95,dim=0).clamp_min(.0001)
    gram=torch.einsum('ntp,n,ntq->tpq',x,w,x);rhs=torch.einsum('ntp,n,ntk->tpk',x,w,T)
    pen=torch.eye(x.shape[2],dtype=x.dtype);pen[0,0]=.01
    best=float('inf')
    for alpha in (.001,.1,10):
        coef=torch.linalg.solve(gram+alpha*pen,rhs)
        y=torch.einsum('ntp,tpk->ntk',v,coef).clamp(-lim,lim)
        sc=torch.tensor([a[-1] for a in vid])[:,None]
        err=vl+sc.square()*(y.square()-2*y*vt).sum(2)
        ls=.5*(err[:,:10].mean(1)+err[:,8:10].mean(1))
        for r,val in zip(vid,ls.tolist()):book.append(dict(family='linear',config=str(alpha),re=r[0],file=r[1],start=r[2],loss=val))
        risk=np.mean([np.mean([float(val) for r,val in zip(vid,ls) if r[0]==g]) for g in set(r[0] for r in vid)])
        if risk<best:
            best=risk;chosen['linear_alpha']=alpha
            torch.save(dict(mean=mean.float(),std=sd.float(),limit=lim.float(),coef=coef.float()),ROOT/'models/linear.pt')
    pd.DataFrame(book).to_csv(OUT/'source_selection.csv.gz',index=False)
    chosen.update(source='forced_fit/forced_dev',source_selection_seconds=time.perf_counter()-start,
                  fit_records=29,fit_conditions=4,dev_records=15,dev_conditions=2,fit_prefixes=len(ids))
    (OUT/'selection.json').write_text(json.dumps(chosen,indent=2)+'\n')
    print(chosen,flush=True)

if __name__=='__main__':train()
