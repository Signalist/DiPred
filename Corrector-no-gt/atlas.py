"""Infer the stationary velocity field from the only observed block using train-only flow means."""
import argparse
import json
import torch

from correct import lowpass, stage
from flow import ROOT, RESULTS, Native, blocks, cases, fields, records, table, zero

LIB=ROOT/'models'/'train_means.pt'


def library():
    tracks=records('train')
    # Equal 440-frame support on every training trajectory.
    means=torch.cat([fields([dict(r,start=20)],0,440).mean(2).cpu() for r in tracks])
    torch.save(dict(means=means,groups=[r['group'] for r in tracks],files=[r['file'] for r in tracks]),LIB)


class Basis:
    def __init__(self,lib,exclude=None):
        mask=[i for i,g in enumerate(lib['groups']) if g!=exclude]
        m=lib['means'][mask].cuda().flatten(1).double()
        self.origin=m.mean(0)
        m=m-self.origin
        # Restrict background estimation to 95% of between-trajectory mean-field variance.
        val,vec=torch.linalg.eigh((m @ m.T).cpu())
        val=val.flip(0).clamp_min(0)
        k=int(torch.searchsorted(val.cumsum(0),.95*val.sum()))+1
        self.axes=(vec.flip(1)[:,:k].T.cuda() @ m) / val[:k,None].cuda().sqrt()
        self.rank=k

    def __call__(self,initial):
        m=initial.mean(2).flatten(1).double()
        p=self.origin+((m-self.origin) @ self.axes.T) @ self.axes
        return p.reshape(-1,2,1,32,64).float()


def features(kind,background,initial,b):
    z=b if kind=='podframe' else b.mean(2,keepdim=True)
    i=initial.mean(2,keepdim=True)
    if kind=='podnobasis':
        a=[i-z]
    else:
        a=[background-z,i-background]
    if kind=='poddual':
        a.append(b-z)
    if kind=='podlead':
        # Constant and zero-mean linear loading of the same two mean discrepancies.
        lead=torch.linspace(-1,1,b.size(2),device=b.device).reshape(1,1,-1,1,1)
        a += [v*lead for v in a]
    return torch.stack([part.expand_as(b) for f in a for part in (f,lowpass(f))],-1)


class Adjust:
    def __init__(self,kind,background,weights):
        self.kind,self.background,self.weights=kind,background,weights

    def __call__(self,initial,history,b,t):
        if self.kind=='podstatic':
            return self.background-b
        f=features(self.kind,self.background,initial,b)
        return torch.einsum('bctyxk,ck->bctyx',f,self.weights[stage(t)])


class AtlasRelease:
    def __init__(self,kind,basis,weights):
        self.kind,self.basis,self.weights=kind,basis,weights

    def __call__(self,initial,history,b,t):
        if t==0:
            self.action=Adjust(self.kind,self.basis(initial),self.weights)
        return self.action(initial,history,b,t)


def atlas_readout(kind,stride,seed):
    lib=torch.load(LIB)
    p=ROOT/'models'/f'{kind}_s{stride}_seed{seed}_r1.pt'
    return AtlasRelease(kind,Basis(lib),None if kind=='podstatic' else torch.load(p,map_location='cuda'))


def fit(kind,stride,seed,native,lib,prepared):
    stats={}
    weights=None
    for rnd in range(2):
        for i,(init,y,bg) in enumerate(prepared):
            action=zero if weights is None else Adjust(kind,bg,weights)
            for t,h,b,q in blocks(native,init,200,stride,action):
                f=features(kind,bg,init,b)
                g=torch.Generator(device=b.device).manual_seed(seed+100*i+t)
                ix=torch.randperm(2048,device=b.device,generator=g)[:256]
                z=f.flatten(3,4)[:,:,:,ix].permute(1,0,2,3,4).reshape(2,-1,f.size(-1)).double()
                r=(y[:,:,t:t+stride]-b).flatten(3,4)[:,:,:,ix].transpose(0,1).reshape(2,-1,1).double()
                s=stage(t)
                if s not in stats:
                    stats[s]=[z.transpose(1,2)@z,z.transpose(1,2)@r]
                else:
                    stats[s][0]+=z.transpose(1,2)@z
                    stats[s][1]+=z.transpose(1,2)@r
        ws=[]
        for s in range(3):
            g,r=stats[s]
            reg=g.diagonal(dim1=-1,dim2=-2).mean(-1)*.002
            ws.append(torch.linalg.solve(g+reg[:,None,None]*torch.eye(g.size(-1),device=g.device),r).squeeze(-1))
        weights=torch.stack(ws).float()
        p=ROOT/'models'/f'{kind}_s{stride}_seed{seed}_r{rnd}.pt'
        torch.save(weights.cpu(),p)
        print(p.name,flush=True)


def prepare():
    data=cases('train',[20,240],200)
    lib=torch.load(LIB)
    cross={g:Basis(lib,g) for g in set(lib['groups'])}
    prepared=[]
    for i in range(0,len(data),6):
        rows=data[i:i+6]
        init=fields(rows,0,20)
        bg=torch.cat([cross[r['group']](init[j:j+1]) for j,r in enumerate(rows)])
        prepared.append((init,fields(rows,20,200),bg))
    return lib,prepared


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--build',action='store_true')
    a.add_argument('--arms',nargs='+',default=['podshared','podframe','poddual','podlead','podnobasis'])
    a.add_argument('--stride',type=int,default=20)
    a.add_argument('--seed',type=int,default=42)
    args=a.parse_args()
    with torch.no_grad():
        native=Native()
        if args.build:
            library()
        lib,prepared=prepare()
        for kind in args.arms:
            fit(kind,args.stride,args.seed,native,lib,prepared)
