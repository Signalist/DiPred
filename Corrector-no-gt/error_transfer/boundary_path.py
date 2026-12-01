"""Fit an initial signed error block and an initialization-conditioned residual anchor."""
import argparse
import time
import torch
from .data import ROOT,Episodes,groups
from .paired import Response,weights_file
from .response import Stats
from .conditional_path import Memory
from .model import phase
from .metrics import record,save
from .crossfit import replicas
from wake_audit.evaluate import configure


def first_file(d,kind,b,seed):
    return ROOT/'weights'/f'initial_{d}_{kind}_{seed}_b{b}.pt'


@torch.inference_mode()
def fit_first(d,kind,backbone,seed):
    begin=time.perf_counter()
    data=Episodes(d,'fit');cases=data.cases(400,'fit',seed)
    head=Response(d,kind,backbone);stats=Stats(head.bands)
    for batch in groups(cases,8):
        a=data.load(batch,20);x=a[:,:,:20].contiguous()
        exc=[r['group' if d=='dipred' else 'file'] for r in batch]
        ref=head.system.reference(x,20,exc)
        s=x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1.e-7)
        p,f=head.inputs(x,x,ref,0,s)
        stats.add(0,f,head.bands.target((a[:,:,20:40]-p)/s))
    w=stats.solve('complex')[0].cpu()
    diff=None
    pilot=weights_file(d,kind,seed,backbone)
    if pilot.is_file():diff=float((w-torch.load(pilot,map_location='cpu')['weights'][0]).abs().max())
    torch.save(dict(w=w,seed=seed,backbone=backbone,mode=kind,origins=len(cases),pilot_max_weight_delta=diff,
                    seconds=time.perf_counter()-begin),first_file(d,kind,backbone,seed))
    print('first fit',d,kind,'pilot numerical difference',diff,flush=True)


def file(d,mode,seed,backbone):
    return ROOT/'weights'/f'boundary_path_{d}_{mode}_{seed}_b{backbone}.pt'


class BoundaryPath:
    def __init__(self,d,arm='ordered',backbone=42,source_seed=42):
        self.d=d;self.arm=arm
        self.kind='unordered' if arm in ('unordered','isotropic_unordered') else 'ordered'
        self.response=Response(d,self.kind,backbone)
        self.model=self.response.system
        self.memory=Memory(d,backbone,self.kind)
        if not arm.endswith('no_pulse'):
            self.first=torch.load(first_file(d,self.kind,backbone,source_seed),map_location='cuda')['w']

    def initialize(self,x,H,exc=None,group=None,ref=None,b=None):
        self.x=x;self.h=x;s=x.square().mean((1,2,3,4)).sqrt().clamp_min(1.e-8);self.s=s
        self.ref=self.model.reference(x,H,exc) if ref is None else ref
        self.b0=self.model.base(x) if b is None else b
        self.q=self.memory.initialize(x,self.b0,s,group,H)
        self.conf=self.memory.variance
        return self

    def step(self,t,w,action='normal',b=None):
        x=self.x
        if b is None:b=self.b0 if t==0 else self.model.base(self.h.contiguous())
        r=self.ref[:,:,t:t+20]
        p=self.model.center(x,self.h,b,r,t)
        if self.response.fixed is not None:
            p=b+self.response.fixed(x,self.h,b,t,r[:,:,:1],p-b)
        if t==0:
            self.h=p
            if not self.arm.endswith('no_pulse') and action!='drop_start':
                s=self.s[:,None,None,None,None];banks=self.response.bands
                f=banks.features(x/s,x/s,b/s,r/s,p/s,self.kind)
                delta=s*self.response.residual(f,self.first,self.response.budget(x,r,s),'ordered')
                if action in ('equal_plus','equal_minus','energy'):
                    even=(delta+delta.flip(2))*.5
                    odd=delta-even
                    fixed=p+even
                    fluct=fixed-fixed.mean(2,keepdim=True)
                    axes=(2,3,4)
                    odd=odd-fluct*((odd*fluct).sum(axes,keepdim=True)/fluct.square().sum(axes,keepdim=True).clamp_min(1.e-14))
                    if action=='energy':
                        total=(fluct+odd).square().sum(axes,keepdim=True)
                        odd=fluct*((total/fluct.square().sum(axes,keepdim=True).clamp_min(1.e-16)).sqrt()-1)
                    delta=even+(-odd if action=='equal_minus' else odd)
                if action=='reverse':delta=delta.flip(2)
                self.h=p+delta
            return self.h,None,None
        m=self.memory
        pc=m.encode(p,self.s)
        diff=self.q[:,t:t+20]-pc;avg=diff.mean(1,keepdim=True)
        ac=diff-avg
        if action=='reverse':ac=ac.flip(1)
        feats=torch.stack((avg.expand_as(ac),ac),-1)
        if self.arm.startswith('isotropic'):feats=feats.sum(-1,keepdim=True)
        if self.arm in ('reliability','magnitude'):
            power=diff.square().mean(1,keepdim=True)
            uncert=self.conf[:,t:t+20].mean(1,keepdim=True) if self.arm=='reliability' else power.mean(2,keepdim=True)
            reliability=power/(power+uncert+1.e-10)
            feats=torch.cat((feats,feats*(2*reliability-1).unsqueeze(-1)),-1)
        self.h=(p+m.decode(torch.einsum('btdk,k->btd',feats,w[phase(t)]),self.s)).contiguous()
        return self.h,pc,feats


@torch.inference_mode()
def study(d,arm,seed,b,role,H,cross):
    begin=time.perf_counter();fit=role=='fit'
    ds=Episodes(d,role);cases=ds.cases(H,role,seed)
    mode='ordered' if arm=='reverse' else arm;key=mode+('_oof' if cross else '')
    path=BoundaryPath(d,mode,b,seed)
    if fit and cross:
        aux=replicas()
        batches=[g for re in sorted({r['re'] for r in cases}) for g in groups([r for r in cases if r['re']==re],8)]
    else:batches=list(groups(cases,8))
    n=1 if mode.startswith('isotropic') else (4 if mode in ('reliability','magnitude') else 2)
    w=torch.zeros(4,n,device='cuda');out=[]
    if not fit:w=torch.load(file(d,key,seed,b),map_location='cuda')['w']
    gram=torch.zeros(4,n,n,device='cuda',dtype=torch.float64);xy=torch.zeros(4,n,device='cuda',dtype=torch.float64)
    for ep in range(3 if fit else 1):
        for batch in batches:
            a=ds.load(batch,H);x=a[:,:,:20].contiguous()
            if fit and cross:path.model.base=aux[int(batch[0]['re'])]
            exc=[r['group' if d=='dipred' else 'file'] for r in batch] if fit else None
            g=torch.tensor([r['re'] for r in batch],device=x.device) if fit else None
            path.initialize(x,H,exc,g)
            for t in range(0,H,20):
                h,pc,f=path.step(t,w,arm);target=a[:,:,20+t:40+t]
                if fit and f is not None:
                    err=(path.memory.encode(target,path.s)-pc).double().flatten()
                    f=f.double().reshape(-1,n);gram[phase(t)]+=f.T@f;xy[phase(t)]+=f.T@err
                elif not fit:record(out,d,seed,role,f'boundary_b{b}_{arm}'+('_oof' if cross else ''),batch,t,h,target)
        if fit:
            diag=gram.diagonal(dim1=1,dim2=2);pen=.08*diag+.01*diag.mean(1,keepdim=True)+1.e-8
            w=torch.linalg.solve(gram+torch.diag_embed(pen),xy.unsqueeze(-1)).squeeze(-1).float().clamp(-1.5,1.5)
            torch.save(dict(w=w.cpu(),epoch=ep,mode=mode,seed=seed,backbone=b,seconds=time.perf_counter()-begin),file(d,key,seed,b))
        print('boundary path',d,arm,role,ep,round(time.perf_counter()-begin,1),flush=True)
    if not fit:save(out,d,role,H,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=('first','fit','score'));p.add_argument('domain',choices=('dipred','forced'))
    p.add_argument('--arms',nargs='+',default=['ordered','unordered']);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--backbone',type=int,default=42);p.add_argument('--role',choices=('dev','test'),default='dev')
    p.add_argument('--horizon',type=int,default=400);p.add_argument('--crossfit',action='store_true')
    a=p.parse_args();configure('cuda')
    for arm in a.arms:
        if a.task=='first':fit_first(a.domain,arm,a.backbone,a.seed)
        else:study(a.domain,arm,a.seed,a.backbone,'fit' if a.task=='fit' else a.role,a.horizon,a.crossfit)
