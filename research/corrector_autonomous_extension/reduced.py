"""Rank-constrained multi-position regression for an entire space-time residual tile."""
from time import perf_counter
import math
import numpy as np
import torch
from torch.nn import functional as F
from research.corrector_autonomous_exploration.training import metrics
from research.corrector_residual_feedback.data import write_tensor
from .data import CACHE,OUT,ROOT,atomic_json,dev,previous,quick,sha,subject,subset,write

ARMS=('TileReduced','TileCenter','TileNoHistory')
RANK=12
OFFSETS=((-1,0),(1,0),(0,-1),(0,1),(-3,0),(3,0),(0,-3),(0,3))


def tile(v):
    n=v.shape[0]
    return F.pixel_unshuffle(v.flatten(1,2),4).permute(0,2,3,1).reshape(n*128,-1)


def image(v,n):
    return F.pixel_shuffle(v.reshape(n,8,16,640).permute(0,3,1,2),4).reshape(n,2,20,32,64)


def features(x,p,h):
    means=torch.cat((h,p-x[:,:,-1:],x-x[:,:,-1:]),1)
    t=torch.arange(20,device=x.device,dtype=x.dtype)+.5
    orders=torch.arange(4,device=x.device,dtype=x.dtype)
    q=torch.cos(torch.pi/20*t[:,None]*orders[None,:])*math.sqrt(2/20)
    q[:,0]*=math.sqrt(.5)
    coarse=F.avg_pool2d(torch.einsum('nctyx,tk->nckyx',means,q).flatten(1,2),4)
    padded=F.pad(coarse,(3,3,3,3))
    shifted=[padded[:,:,3+dy:11+dy,3+dx:19+dx] for dx,dy in OFFSETS]
    halo=torch.cat(shifted,1).permute(0,2,3,1).reshape(len(x)*128,-1)
    return torch.cat((tile(means),halo),1)


def columns(arm,device):
    d=1920+24*len(OFFSETS)
    idx=torch.arange(d,device=device)
    if arm=='TileCenter':
        return idx[:1920]
    if arm=='TileNoHistory':
        return idx[(idx>=640)&((idx<1920)|((idx-1920)%24>=8))]
    return idx


def fit(data,ids):
    device=data.p.device
    n=1920+24*len(OFFSETS)
    A=torch.zeros(n,n,dtype=torch.float64,device=device)
    B=torch.zeros(n,640,dtype=A.dtype,device=device)
    groups=previous.groups([data.cases[i] for i in ids])
    for chunk in torch.tensor(ids).split(8):
        x,p,y=(v[chunk] for v in (data.x,data.p,data.y))
        z=features(x,p,x-data.previous_p[chunk]).double()
        r=tile(y-p).double()
        w=torch.tensor([1/len(groups[data.cases[i]['file']]) for i in chunk],device=device,dtype=A.dtype)
        w=w.repeat_interleave(128)[:,None].sqrt()
        zw=z*w
        A.addmm_(zw.T,zw)
        B.addmm_(zw.T,r*w)
    models={}
    for arm in ARMS:
        idx=columns(arm,device)
        a=A.index_select(0,idx).index_select(1,idx)
        b=B.index_select(0,idx)
        diag=a.diag().clamp_min(a.diag().mean()*1e-6)
        gram=a+.005*torch.diag(diag)
        L=torch.linalg.cholesky(gram)
        white=torch.linalg.solve_triangular(L,b,upper=False)
        lam,v=torch.linalg.eigh(white.T@white)
        right=v[:,-RANK:].T.contiguous()
        left=torch.linalg.solve_triangular(L.T,white@right.T,upper=True)
        normal_error=(gram@left-b@right.T).abs().max()/b.abs().max()
        assert normal_error<1e-9
        models[arm]=dict(left=left.float(),right=right.float(),normal_error=float(normal_error),
                         fitted_fraction=float(lam[-RANK:].sum()/lam.clamp_min(0).sum()))
    return models


def forecast(data,arm,model,h=None):
    h=data.x-data.previous_p if h is None else h
    idx=columns(arm,data.p.device)
    outputs=[]
    for x,p,q in zip(data.x.split(12),data.p.split(12),h.split(12)):
        z=features(x,p,q).index_select(1,idx)
        outputs.append(image((z@model['left'])@model['right'],len(x)))
    return torch.cat(outputs)


def run():
    assert not (OUT/'FROZEN.json').exists()
    begin=perf_counter()
    s=subject()
    train=s.get('train')[0]
    _,extended=dev(s)
    valid=quick(extended)
    tracks=sorted(previous.groups(train.cases))
    ids=[i for i,c in enumerate(train.cases) if tracks.index(c['file'])%4!=0]
    held=subset(train,sorted(set(range(len(train.cases)))-set(ids)))
    # Confirm all sixteen phase coordinates recover the native tile ordering.
    assert torch.equal(image(tile(train.x[:2]),2),train.x[:2])
    fitted=fit(train,ids)
    rows=[]
    for arm,m in fitted.items():
        path=OUT/'checkpoints'/f'{arm}_fold0.pt'
        write_tensor(path,{k:v.cpu() for k,v in m.items() if isinstance(v,torch.Tensor)})
        for name,d in [('train_fold0',held),('quick_dev72',valid)]:
            prediction=forecast(d,arm,m)
            score,per=metrics(d,prediction)
            rec=dict(arm=arm,split=name,**score,by_track=per,numerical_error=m['normal_error'],
                     fitted_fraction=m['fitted_fraction'],path=str(path.relative_to(ROOT)),sha256=sha(path),
                     rank=RANK,parameters=m['left'].numel()+m['right'].numel())
            rows.append(rec)
            print('TILE',arm,name,score['mse'],flush=True)
    atomic_json(OUT/'tile_screening.json',dict(rows=rows,updates=0,train_files=sorted({train.cases[i]['file'] for i in ids}),
                held_files=sorted(previous.groups(held.cases)),training_windows=len(ids),seconds=perf_counter()-begin))

if __name__=='__main__':
    run()
