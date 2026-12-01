"""Drive the residual response from the observed initial boundary instead of recycled synthetic history."""
import argparse
import time
import torch
from .data import ROOT,Episodes,groups
from .metrics import record,save
from .paired import Response,weights_file
from .response import Stats
from .model import phase
from .crossfit import replicas
from wake_audit.evaluate import configure


def file(d,arm,seed,b):
    return ROOT/'weights'/f'anchored_{d}_{arm}_{seed}_b{b}.pt'


class Boundary:
    def __init__(self,d,mode,backbone):
        self.mode=mode
        self.kind='unordered' if mode=='unordered' else 'ordered'
        self.response=Response(d,self.kind,backbone)
        self.system=self.response.system;self.bands=self.response.bands
        self.initial=torch.load(weights_file(d,self.kind,42,42),map_location='cuda')['weights'][0]

    def begin(self,x,H,exc):
        self.h=self.x=x
        self.s=x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1.e-7)
        self.ref=self.system.reference(x,H,exc)
        b=self.system.base(x);p=self.center(b,self.ref[:,:,:20],0)
        s=self.s;r=self.ref[:,:,:20]
        f=self.bands.features(x/s,x/s,b/s,r/s,p/s,self.kind)
        first=p+s*self.response.residual(f,self.initial,self.response.budget(x,r,s),'ordered')
        self.b0=b;self.first=first
        self.state=first if self.mode!='no_innovation' else b

    def center(self,b,r,t):
        p=self.system.center(self.x,self.h,b,r,t)
        if self.response.fixed is not None:p=b+self.response.fixed(self.x,self.h,b,t,r[:,:,:1],p-b)
        return p

    def step(self,t,w,arm):
        r=self.ref[:,:,t:t+20]
        b=self.b0 if t==0 else self.system.base(self.h.contiguous())
        p=self.center(b,r,t);s=self.s
        if t==0:
            self.h=self.first
            return self.h,p,None
        # All four fields in this signed space-time readout are exogenous to the evolving prediction.
        # The only path from previous releases to the new field is the actual frozen base forecast.
        mode='reverse' if arm=='reverse' else self.kind
        f=self.bands.features(self.x/s,self.state/s,self.b0/s,r/s,r/s,mode)
        if w is not None:
            delta=self.response.residual(f,w[phase(t)],self.response.budget(self.x,r,s),'ordered')
            self.h=(p+s*delta).contiguous()
        else:self.h=p.contiguous()
        return self.h,p,f


@torch.inference_mode()
def run(d,arm,seed,b,role,H,cross):
    start=time.perf_counter();fit=role=='fit';ds=Episodes(d,role);cases=ds.cases(H,role,seed)
    mode='ordered' if arm=='reverse' else arm
    path=Boundary(d,mode,b)
    key=mode+('_oof' if cross else '');weights=None
    if not fit:weights=torch.load(file(d,key,seed,b),map_location='cuda')['w']
    if fit and cross:
        aux=replicas()
        batches=[g for re in sorted({r['re'] for r in cases}) for g in groups([r for r in cases if r['re']==re],8)]
    else:batches=list(groups(cases,8))
    stats=Stats(path.bands);out=[]
    for ep in range(3 if fit else 1):
        for batch in batches:
            if fit and cross:path.system.base=aux[int(batch[0]['re'])]
            a=ds.load(batch,H);x=a[:,:,:20].contiguous()
            exc=[r['group' if d=='dipred' else 'file'] for r in batch] if fit else None
            path.begin(x,H,exc)
            for t in range(0,H,20):
                h,p,f=path.step(t,weights,arm);target=a[:,:,20+t:40+t]
                if fit and t:
                    y=path.bands.target((target-p)/path.s)
                    stats.add(phase(t),f,y)
                elif not fit:record(out,d,seed,role,f'anchored_b{b}_{arm}'+('_oof' if cross else ''),batch,t,h,target)
        if fit:
            weights=stats.solve('complex')
            torch.save(dict(w=weights.cpu(),epoch=ep,seed=seed,backbone=b,seconds=time.perf_counter()-start),
                       file(d,key,seed,b))
        print('boundary',d,arm,role,ep,round(time.perf_counter()-start,1),flush=True)
    if not fit:save(out,d,role,H,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=('fit','score'));p.add_argument('domain',choices=('forced','dipred'))
    p.add_argument('--seed',type=int,default=42);p.add_argument('--backbone',type=int,default=42)
    p.add_argument('--arms',nargs='+',default=['ordered','unordered','no_innovation']);p.add_argument('--role',choices=('dev','test'),default='dev')
    p.add_argument('--horizon',type=int,default=400);p.add_argument('--crossfit',action='store_true')
    a=p.parse_args();configure('cuda')
    for arm in a.arms:run(a.domain,arm,a.seed,a.backbone,'fit' if a.task=='fit' else a.role,a.horizon,a.crossfit)
