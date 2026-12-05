"""Physical-field adaptations of feature-based model averaging and covariance-aware stacking."""
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd
from combine_data import ROOT,CACHE,POOLS,torch,probability,file_hash

# The direct Booster API does not use optional sklearn. Older sklearn on this host
# enumerates unrelated package metadata that is inaccessible to this account.
if 'sklearn' not in sys.modules:
    sys.modules['sklearn']=None
    try:import xgboost as xgb
    finally:sys.modules.pop('sklearn',None)
else:import xgboost as xgb


def cols(a,k):
    if k==6:
        return np.concatenate((a[...,:6],a[...,11:17],a[...,22:]),axis=-1)
    return a


def soft(a):
    v=np.exp(a-a.max(-1,keepdims=True))
    return v/v.sum(-1,keepdims=True)


def data(role):
    p=CACHE/f'combo_{role}.pt'
    assert file_hash(p)==json.loads((ROOT/'combination_cache.json').read_text())[role]['sha256']
    return torch.load(p,map_location='cpu')


def arrays(d,k):
    x=cols(d['x'].numpy(),k)
    gram=d['gram'].numpy()[...,:k,:k]
    wt=(len(d['rows'])*probability(d['rows'])).astype(np.float32)
    wt=np.repeat(wt,gram.shape[1]*gram.shape[2]*gram.shape[3]*gram.shape[4])
    return x.reshape(-1,x.shape[-1]),np.ascontiguousarray(gram.reshape(-1,k,k)),wt


def train(kind,k,tr,va,rounds=96):
    x,g,w=arrays(tr,k);xx,gg,ww=arrays(va,k)
    d=xgb.DMatrix(x,label=np.zeros(len(x)),nthread=4);dv=xgb.DMatrix(xx,nthread=4)
    trscale=.02**2
    g=g/trscale;diag=g.diagonal(axis1=-2,axis2=-1)
    weights=w[:,None]
    prep=time.perf_counter()
    def obj(pred,dm):
        p=soft(pred.reshape(-1,k))
        if kind=='fforma':
            mu=(p*diag).sum(1,keepdims=True)
            grad=p*(diag-mu)
            hess=diag*p*(1-p)-grad*p
        else:
            gp=np.einsum('bij,bj->bi',g,p,optimize=False)
            mu=(gp*p).sum(1,keepdims=True)
            grad=2*p*(gp-mu)
            # Nonnegative diagonal curvature bound, including changing softmax logits.
            hess=2*p*(abs(gp-mu)+p*(diag-2*gp+mu).clip(0))
        return (weights*grad).astype('f').reshape(-1),(weights*hess.clip(1e-7)).astype('f').reshape(-1)

    params=dict(max_depth=3,eta=.10,min_child_weight=1,max_bin=32,subsample=1.,colsample_bytree=1.,
               tree_method='hist',nthread=4,objective='multi:softprob',num_class=k,seed=42,verbosity=0)
    booster=xgb.Booster(params,[d]);best=float('inf');stats=[]
    for i in range(1,rounds+1):
        booster.update(d,i-1,obj)
        if i in (1,8,16,32,64,96) or i==rounds:
            p=soft(booster.predict(dv,output_margin=True).reshape(-1,k))
            mse=np.einsum('bi,bij,bj->b',p,gg,p)
            score=float(ww@mse/ww.sum())
            stats.append(dict(round=i,source_mse=score,seconds=time.perf_counter()-prep))
            if score<best:
                best=score
                booster.save_model(str(ROOT/f'combine_{kind}{k}.json'))
            print(kind,k,i,score,flush=True)
    pd.DataFrame(stats).to_csv(ROOT/f'combine_{kind}{k}_curve.csv',index=False)


def simplex(v):
    u=torch.sort(v,dim=-1,descending=True).values
    ix=torch.arange(1,v.shape[-1]+1,device=v.device)
    shift=(u.cumsum(-1)-1)/ix
    i=(u>shift).sum(-1,keepdim=True).clamp_min(1)-1
    return (v-shift.gather(-1,i)).clamp_min(0)


def local_weights(stat,lam):
    # [B,C,3,2,4,6,6]; update simplex using only observed errors.
    diag=stat.diagonal(dim1=-2,dim2=-1)
    scale=diag.mean(-1,keepdim=True).clamp_min(1e-20)
    g=stat/scale[...,None]
    prior=(1/(.0001+diag/scale));prior=prior/prior.sum(-1,keepdim=True)
    p=prior
    lips=g.diagonal(dim1=-2,dim2=-1).sum(-1,keepdim=True)+lam
    for _ in range(35):p=simplex(p-((g@p[...,None])[...,0]+lam*(p-prior))/lips.clamp_min(1e-9))
    return p


def analytic(tr,va):
    import os
    entry={'pool':{},'local':{}}
    for k in POOLS:
        # Source-file-equal constant convex forecast. No validation labels needed.
        g=tr['gram'][...,:k,:k].double().mean((1,2,3,4))
        wt=torch.tensor(probability(tr['rows']),dtype=torch.float64)
        g=(g*wt[:,None,None]).sum(0);p=g.new_full((k,),1/k)
        for _ in range(3000):p=simplex(p-(g@p)/g.trace().clamp_min(1e-20))
        entry['pool'][k]=p.tolist()
    # Full source selection, use actual 20-frame issued fields for alignment of 2/5/8
    # support bins and target bands (ordinary FFORMA uses independent five-frame bins).
    from combine_data import source,Library,support_gram
    x,b,v,y,rows=source('source_selection');lib=Library()
    fitw=torch.tensor(probability(rows),device='cuda',dtype=torch.float32)
    vals={l:[] for l in [.02,.2,2.]}
    for j in range(0,len(x),4):
        sl=slice(j,j+4);xx=x[sl].cuda();a,_,_=lib(xx,b[sl].cuda(),v[sl].cuda())
        gram=support_gram(xx)
        for l in vals:
            p=local_weights(gram,l).permute(0,1,5,2,3,4)
            p=p.index_select(3,torch.tensor([0]*2+[1]*3+[2]*15,device='cuda')).repeat_interleave(16,4).repeat_interleave(16,5)
            vals[l].append(((a[:,:,:6]*p).sum(2)-y[sl].cuda()).square().flatten(1).mean(1))
    scores={l:float(fitw@torch.cat(vals[l])) for l in vals}
    entry['local']=dict(selection=scores,lam=min(scores,key=scores.get))
    # Calibrate unavailable prefix scales only for appended candidates. MAE of actual
    # [fit] future vs median support RMS over original experts. Keep component dimension.
    fitg=tr['support'].diagonal(dim1=-2,dim2=-1).clamp_min(0).sqrt().median(-1).values.mean((2,3,4))
    mae=tr['mae'][...,6:].mean((2,3,4))
    wt=torch.tensor(probability(tr['rows']),dtype=torch.float32)
    ref=(fitg*wt[:,None]).sum(0)
    entry['extra_mae_ratio']=((mae*wt[:,None,None]).sum(0)/ref[:,None].clamp_min(1e-12)).tolist()
    (ROOT/'combine_constants.json').write_text(json.dumps(entry,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['fforma','stack','constants']);p.add_argument('--pool',type=int,nargs='+',default=list(POOLS))
    a=p.parse_args();tr=data('fit');va=data('source_selection')
    if a.kind=='constants':analytic(tr,va)
    else:
        for k in a.pool:train(a.kind,k,tr,va)
