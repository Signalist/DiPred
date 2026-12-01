"""Correct a frozen forecast in coherent velocity modes and their orthogonal complement."""
import argparse
import time
import torch
from .data import ROOT,Episodes,groups
from .model import System,phase
from .conditional_path import Memory
from .paired import Response,weights_file
from .metrics import record,save
from .crossfit import replicas
from wake_audit.evaluate import configure


def means(d):
    data=Episodes(d,'fit');items=[]
    for row in data.rows:
        a=torch.tensor(data.arrays[row['file']][:,::4].copy(),device='cuda')
        items.append(a.mean(1)/a.square().mean().sqrt().clamp_min(1.e-8))
    torch.save(dict(means=torch.stack(items).cpu(),files=[r['file'] for r in data.rows]),ROOT/'weights'/f'physical_means_{d}.pt')


def file(d,mode,seed,backbone):
    return ROOT/'weights'/f'projected_{d}_{mode}_{seed}_b{backbone}.pt'


class Projected:
    def __init__(self,d,backbone,arm):
        self.arm=arm
        self.mode='unordered' if arm in ('unordered','fixed_unordered') else 'ordered'
        self.memory=Memory(d,backbone,self.mode)
        self.response=Response(d,self.mode,backbone)
        self.system=self.response.system
        self.init_weights=torch.load(weights_file(d,self.mode,42,42),map_location='cuda')['weights'][0]
        self.templates=torch.load(ROOT/'weights'/f'physical_means_{d}.pt',map_location='cuda')['means']

    def initialize(self,x,H,exclude,group):
        self.x=x;self.h=x
        self.s=x.square().mean((1,2,3,4)).sqrt().clamp_min(1.e-8)
        self.b=self.system.base(x);self.free=x
        self.q=self.memory.initialize(x,self.b,self.s,group,H)
        weights=self.memory.w[:,:,None,None,None]
        source=(self.templates[self.memory.index]*weights).sum(1)[:,:,None]*self.s[:,None,None,None,None]
        self.anchor=self.orthogonal(source)
        self.initial=self.orthogonal(x.mean(2,keepdim=True))
        self.s0=self.s[:,None,None,None,None]
        # Only the optional initialization estimator needs the legacy reference.
        if self.arm!='no_pulse':
            ref=self.system.reference(x,20,exclude)
            p=self.system.center(x,x,self.b,ref,0)
            if self.response.fixed is not None:p=self.b+self.response.fixed(x,x,self.b,0,ref[:,:,:1],p-self.b)
            f=self.response.bands.features(x/self.s0,x/self.s0,self.b/self.s0,ref/self.s0,p/self.s0,self.mode)
            self.start=p if self.arm=='fixed_no_pulse' else p+self.s0*self.response.residual(f,self.init_weights,self.response.budget(x,ref,self.s0),'ordered')

    def orthogonal(self,v):
        basis=self.memory.state['basis']
        z=v.transpose(1,2).flatten(2)
        return (z-(z@basis)@basis.T).reshape(len(v),-1,2,32,64).transpose(1,2)

    def step(self,t,w,action):
        if t==0:b=self.b
        elif self.arm=='fixed_prior':b=None
        else:b=self.system.base((self.free if self.arm=='fixed_open' else self.h).contiguous())
        self.free=b
        if t==0 and self.arm!='no_pulse':
            self.h=self.start
            return self.h,None,None
        m=self.memory
        if self.arm.startswith('fixed'):
            # The two orthogonal spatial projections sum to a full physical velocity reference.
            mean_proj=m.state['mu']@m.state['basis']/64
            reference=m.decode(self.q[:,t:t+20]+mean_proj,self.s)+self.anchor
            template_delta=(self.initial-self.anchor).expand_as(reference)
            if self.arm=='fixed_prior':
                b=reference
                f=template_delta.unsqueeze(-1)
            else:
                delta=reference-b
                if action=='reverse':delta=delta.flip(2)
                f=torch.stack((delta,template_delta),-1)
            self.h=(b+torch.einsum('bctyxk,ck->bctyx',f,w[phase(t)])).contiguous()
            return self.h,b,f
        delta=self.q[:,t:t+20]-m.encode(b,self.s)
        low=m.decode(delta,self.s)
        avg=low.mean(2,keepdim=True)
        high=self.orthogonal(b);hm=high.mean(2,keepdim=True)
        values=[avg.expand_as(b),low-avg,(self.anchor-hm).expand_as(b),
                (self.initial-self.anchor).expand_as(b),hm-high]
        if action=='reverse':values[1]=values[1].flip(2)
        if self.arm=='no_ac':values[1]=torch.zeros_like(b)
        f=torch.stack(values,-1)
        self.h=(b+torch.einsum('bctyxk,ck->bctyx',f,w[phase(t)])).contiguous()
        return self.h,b,f


@torch.inference_mode()
def run(d,arm,seed,backbone,role,H,cross):
    begin=time.perf_counter();training=role=='fit'
    caseset=Episodes(d,role);cases=caseset.cases(H,role,seed)
    mode='ordered' if arm=='reverse' else arm
    path=Projected(d,backbone,mode);key=mode+('_oof' if cross else '')
    if training and cross:
        aux=replicas()
        batches=[g for re in sorted({r['re'] for r in cases}) for g in groups([r for r in cases if r['re']==re],8)]
    else:batches=list(groups(cases,8))
    width=1 if mode=='fixed_prior' else (2 if mode.startswith('fixed') else 5)
    out=[];w=torch.zeros(4,2,width,device='cuda')
    if not training:w=torch.load(file(d,key,seed,backbone),map_location='cuda')['w']
    gram=torch.zeros(4,2,width,width,device='cuda',dtype=torch.float64);xy=torch.zeros_like(w,dtype=torch.float64)
    for epoch in range(3 if training else 1):
        for batch in batches:
            if training and cross:path.system.base=aux[int(batch[0]['re'])]
            a=caseset.load(batch,H);x=a[:,:,:20].contiguous()
            exclude=[r['group' if d=='dipred' else 'file'] for r in batch] if training else None
            reg=torch.tensor([r['re'] for r in batch],device=x.device) if training else None
            path.initialize(x,H,exclude,reg)
            for t in range(0,H,20):
                v,b,f=path.step(t,w,arm);target=a[:,:,20+t:40+t]
                if training and f is not None:
                    error=((target-b)/path.s0).transpose(0,1).reshape(2,-1)
                    f=(f/path.s0.unsqueeze(-1)).transpose(0,1).reshape(2,-1,width)
                    gram[phase(t)]+=f.transpose(1,2)@f
                    xy[phase(t)]+=torch.einsum('cnk,cn->ck',f,error)
                elif not training:record(out,d,seed,role,f'projected_b{backbone}_{arm}'+('_oof' if cross else ''),batch,t,v,target)
        if training:
            diag=gram.diagonal(dim1=-2,dim2=-1)
            penalty=.04*diag+.002*diag.mean(-1,keepdim=True)+1.e-7
            w=torch.linalg.solve(gram+torch.diag_embed(penalty),xy.unsqueeze(-1)).squeeze(-1).float().clamp(-.5,1.2)
            torch.save(dict(w=w.cpu(),epoch=epoch,domain=d,mode=mode,seed=seed,backbone=backbone,seconds=time.perf_counter()-begin),
                       file(d,key,seed,backbone))
        print('projected',d,arm,role,epoch,round(time.perf_counter()-begin,1),flush=True)
    if not training:save(out,d,role,H,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=('means','fit','score'));p.add_argument('domain',choices=('forced','dipred'))
    p.add_argument('--arms',nargs='+',default=['ordered','unordered','fixed','no_pulse','no_ac']);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--backbone',type=int,default=42);p.add_argument('--role',choices=('dev','test'),default='dev');p.add_argument('--horizon',type=int,default=400)
    p.add_argument('--crossfit',action='store_true');a=p.parse_args();configure('cuda')
    if a.task=='means':means(a.domain)
    else:
        for arm in a.arms:run(a.domain,arm,a.seed,a.backbone,'fit' if a.task=='fit' else a.role,a.horizon,a.crossfit)
