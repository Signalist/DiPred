"""Frozen Fourier predictors and both source-only reference families."""
import json
import numpy as np
import torch
from reliability.backbone import configure
from long_piv import backbone
from conditional_rollout.adapt import Plan
from conditional_rollout.source import tensors
from conditional_rollout.memory import flatten,unflatten
from .data import WEIGHTS,OUT,SEEDS,records,storage,read,save

def forced_backbones():
    # Same architecture, data normalization, seed, update count and BPTT curriculum as the original FNO.
    rows=[dict(r,start=s) for r in records('forced_fit') for s in np.linspace(0,3730,6,dtype=int)]
    data=read(rows,0,260)
    from types import FunctionType
    scope=dict(backbone.train.__globals__,RESULTS=OUT,path=lambda d,s:WEIGHTS/f'fno_{d}_{s}.pt')
    train=FunctionType(backbone.train.__code__,scope)
    for seed in SEEDS:train('forced',seed,data)

class Native:
    def __init__(self,kind,seed):
        self.kind=kind
        if kind=='forced':
            self.net=backbone.FourierForecast().cuda();self.net.load_state_dict(torch.load(WEIGHTS/f'fno_forced_{seed}.pt'))
            self.net.eval().requires_grad_(False)
        elif kind=='dipred':
            from flow import Native as D
            from spatial_subspace.common import Background
            self.net=D();self.source_speed=Background().templates.speed.median()
        else:self.net=backbone.load('naca' if kind=='airfoil' else 'cylinder',seed)
    def scale(self,x):
        return self.source_speed/x.square().sum(1,keepdim=True).mean((2,3,4),keepdim=True).sqrt().clamp_min(1e-10) if self.kind=='dipred' else torch.ones_like(x[:,:1,:1,:1,:1])
    def __call__(self,h,scale):
        return self.net((h*scale).contiguous())/scale

def fit_library(domain):
    rows=records(domain+'_fit');block=[];scales=[]
    for r in rows:
        v=np.load(storage(r),mmap_mode='r')
        a=flatten(torch.from_numpy(v[:,::20].copy())[None].cuda())[0]
        s=a.square().mean().sqrt();scales.append(s);block.append(a/s)
    A=torch.cat(block);mu=A.mean(0);torch.manual_seed(391)
    _,_,u=torch.pca_lowrank(A-mu,q=36,center=False,niter=3);u=u[:,:24].contiguous()
    codes=[];shape=[];freq=[]
    for r,s in zip(rows,scales):
        v=np.load(storage(r),mmap_mode='r')
        z=flatten(torch.from_numpy(v.copy())[None].cuda())[0]/s-mu
        coeff=z@u;codes.append(coeff.half().cpu())
        _,_,vloc=torch.pca_lowrank(z[::10]-z[::10].mean(0),q=5,center=False,niter=2);shape.append(vloc[:,:2].cpu())
        zz=(z-z.mean(0))@vloc[:,:2];zz=zz/zz.std(0).clamp_min(1e-7)
        phi=torch.atan2(zz[:,1],zz[:,0]);diff=phi[1:]-phi[:-1]
        freq.append(float(torch.atan2(diff.sin(),diff.cos()).mean().abs()))
    torch.save(dict(files=[r['file'] for r in rows],scale=torch.stack(scales).cpu(),mu=mu.cpu(),basis=u.cpu(),
                    codes=torch.stack(codes),planes=torch.stack(shape),freq=freq),WEIGHTS/f'analog_{domain}.pt')

class Reference:
    def __init__(self,domain):
        self.domain=domain
        self.library=torch.load(WEIGHTS/f'analog_{domain}.pt',map_location='cuda')
        if domain=='station':self.source=tensors()
    def build(self,x,horizon,names=None):
        lib=self.library;n=len(x);device=x.device
        s=flatten(x).square().mean((1,2)).sqrt().clamp_min(1e-8)
        obs=flatten(x)/s[:,None,None];q=(obs-lib['mu'])@lib['basis']
        # Match four ordered five-frame means. Only training endpoints followed by a complete trajectory are indexed.
        starts=torch.arange(0,lib['codes'].shape[1]-1220+1,8,device=device)
        taps=torch.arange(20,device=device);hist=lib['codes'][:,starts[:,None]+taps].float()
        desc=hist.reshape(len(hist),len(starts),4,5,24).mean(3).flatten(2)
        query=q.reshape(n,4,5,24).mean(2).flatten(1)
        ds=(s[:,None].log()-lib['scale'].log()[None]).abs()
        if names:
            for i,key in enumerate(names):
                if key in lib['files']:
                    # A query on a forced source Reynolds number must also exclude its other frequencies.
                    group=key.split('_')[0] if self.domain=='forced' else key
                    excluded=[j for j,nm in enumerate(lib['files']) if (nm.split('_')[0] if self.domain=='forced' else nm)==group]
                    ds[i,excluded]=100.
        distances=torch.cdist(query,desc.flatten(0,1)).square().reshape(n,len(hist),len(starts))/(4*4096)+1.8*ds[:,:,None].square()
        dist,ids=distances.flatten(1).topk(24,largest=False)
        ti=ids//len(starts);si=starts[ids%len(starts)];w=torch.softmax(-(dist-dist[:,:1])/(dist[:,-1:]-dist[:,:1]).clamp_min(.0001)*2,1)
        lead=torch.arange(horizon,device=device)
        codes=lib['codes'][ti[:,:,None],si[:,:,None]+20+lead].float()
        seq=(codes*w[:,:,None,None]).sum(1)
        analog=unflatten((lib['mu']+seq@lib['basis'].T)*s[:,None,None])
        near=ti[:,0]
        per_file=distances.min(2).values.clone()
        per_file.scatter_(1,near[:,None],float('inf'))
        alt=lib['planes'][per_file.argmin(1)]
        basis=lib['planes'][near];mean=lib['mu'][None]*s[:,None]
        freq=torch.tensor(lib['freq'],device=device)[ti];rate=(freq*w).sum(1)
        spread=(w*(freq-rate[:,None]).square()).sum(1).sqrt()/rate.clamp_min(.003)
        misfit=dist[:,0].sqrt();support=torch.ones_like(misfit)
        if self.domain=='station':
            p=Plan(x,self.source,horizon,names,['ordered','level','clock','sym'])
            target=p.paths['ordered'];simple=p.paths['clock'];level=p.paths['level'];sym=p.paths['sym']
            basis=p.basis;misfit=p.misfit;support=p.support;spread=p.spread
            # Local physical reference center for modal coordinates.
            mean=flatten(p.ref)[:,0]
        else:
            target=analog;simple=unflatten((lib['mu']+seq[:,:,:2]@lib['basis'][:,:2].T)*s[:,None,None])
            level=simple;sym=unflatten(lib['mu'][None,None].expand(n,horizon,-1)*s[:,None,None])
        return dict(R=target,cheap=simple,analog=analog,level=level,sym=sym,basis=basis,alternative=alt,global_plane=lib['basis'][:,:2].expand(n,-1,-1),
                    mean=mean,unit=s,rate=rate,spread=spread,misfit=misfit,support=support,dist=dist[:,0].sqrt(),uncertainty=seq.std(1).square().mean(1).sqrt())

if __name__=='__main__':
    import sys
    configure()
    for arg in sys.argv[1:]:
        forced_backbones() if arg=='backbones' else fit_library(arg)
