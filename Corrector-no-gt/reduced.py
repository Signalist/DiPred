"""Reduced-rank regression in forecast lead space with native and own-trajectory samples."""
import argparse
import json
import math

import torch
import torch.nn.functional as F

from correct import lowpass, modes, stage
from flow import RESULTS, ROOT, Native, blocks, cases, fields, zero


def features(initial,history,b):
    a=initial.mean(2,keepdim=True)
    hm=history.mean(2,keepdim=True)
    bm=b.mean(2,keepdim=True)
    fields0=[a-bm,hm-bm,lowpass(a)-a,modes(initial),modes(history),modes(b)]
    field=torch.cat(fields0,dim=2).flatten(1,2)
    # Translations on a finite crop. Border repetition avoids a periodicity assumption.
    pad=F.pad(field,(6,6,3,3),mode='replicate')
    offsets=[(-6,0),(-2,0),(2,0),(6,0),(0,-3),(0,3)]
    return torch.cat([field,lowpass(field)]+
            [pad[:,:,3+dy:35+dy,6+dx:70+dx] for dx,dy in offsets],dim=1)


def basis(t,rank,kind,yy,predictable):
    if kind=='dct':
        j=torch.arange(t,device=yy.device,dtype=yy.dtype)+.5
        k=torch.arange(rank,device=yy.device,dtype=yy.dtype)
        q=(math.pi*k[:,None]*j/t).cos().T*(2/t)**.5
        q[:,0]=1/t**.5
        return q
    mat=yy if kind=='pca' else predictable
    return torch.linalg.eigh(((mat+mat.T)*.5).cpu()).eigenvectors[:,-rank:].flip(1).to(yy)


def solve(stats,arm,stride):
    kind=arm[2:-1]
    rank=int(arm[-1])
    weights,meta=[],[]
    for st in range(3):
        xx,xy,yy=stats[st]
        reg=xx.diagonal().mean()*.003
        w=torch.linalg.solve(xx+torch.eye(len(xx),device=xx.device)*reg,xy)
        stage_w=[]
        for c,(v,cy) in enumerate(zip(w.split(stride,dim=1),xy.split(stride,dim=1))):
            predictable=v.T@cy
            if kind=='full':
                q=torch.eye(stride,device=xx.device,dtype=xx.dtype)
            else:
                q=basis(stride,min(rank,stride),kind,yy[c],predictable)
            stage_w.append((v@q@q.T).T)
            meta.append(dict(stage=st,channel=c,basis=q.T.cpu().tolist(),
                  fraction_residual_energy=float((q.T@yy[c]@q).trace()/yy[c].trace()),
                  fraction_explainable=float((q.T@predictable@q).trace()/predictable.trace()),
                  fit_explainable_fraction=float(predictable.trace()/yy[c].trace())))
        weights.append(torch.cat(stage_w))
    return torch.stack(weights).float(),meta


class Reduced:
    def __init__(self,weights):
        self.weights=weights
    def __call__(self,initial,history,b,t):
        z=features(initial,history,b)
        w=self.weights[stage(t)]
        return F.conv2d(z,w[:,:,None,None]).reshape_as(b)


def load_reduced(arm,stride,seed):
    return Reduced(torch.load(ROOT/'models'/f'{arm}_s{stride}_seed{seed}_r1.pt',map_location='cuda'))


def prep():
    rows=cases('train',[20,240],200)
    return [(fields(rows[i:i+6],0,20),fields(rows[i:i+6],20,200)) for i in range(0,len(rows),6)]


def moments(data,native,action,stride,seed):
    stats={}
    for i,(init,y) in enumerate(data):
        for t,h,b,q in blocks(native,init,200,stride,action):
            z=features(init,h,b)
            g=torch.Generator(device=z.device).manual_seed(seed+100*i+t)
            ix=torch.randperm(2048,device=z.device,generator=g)[:256]
            f=z.flatten(2)[:,:,ix].transpose(1,2).reshape(-1,z.size(1)).double()
            r=(y[:,:,t:t+stride]-b).flatten(3)[:,:,:,ix].permute(0,3,1,2).reshape(-1,2*stride).double()
            yc=r.reshape(-1,2,stride).transpose(0,1)
            terms=[f.T@f,f.T@r,yc.transpose(1,2)@yc]
            s=stage(t)
            if s not in stats:
                stats[s]=terms
            else:
                for a,v in zip(stats[s],terms):
                    a+=v
    return stats


def fit(arms,stride,seed):
    native=Native()
    data=prep()
    native_stats=moments(data,native,zero,stride,seed)
    for arm in arms:
        w,meta=solve(native_stats,arm,stride)
        dst=ROOT/'models'/f'{arm}_s{stride}_seed{seed}_r0.pt'
        torch.save(w.cpu(),dst)
        stats=moments(data,native,Reduced(w),stride,seed)
        stats={s:[v+k for v,k in zip(m,native_stats[s])] for s,m in stats.items()}
        w,meta=solve(stats,arm,stride)
        torch.save(w.cpu(),dst.with_name(dst.name.replace('_r0','_r1')))
        (RESULTS/f'basis_{arm}_s{stride}_seed{seed}.json').write_text(json.dumps(meta)+'\n')
        print(arm,stride,seed,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--arms',nargs='+',default=['rrpred4','rrpca4','rrdct4','rrfull0','rrpred1','rrdct1'])
    a.add_argument('--stride',type=int,default=20)
    a.add_argument('--seed',type=int,default=42)
    args=a.parse_args()
    with torch.no_grad():
        fit(args.arms,args.stride,args.seed)
