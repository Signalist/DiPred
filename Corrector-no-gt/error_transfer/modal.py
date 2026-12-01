"""Full-field correction driven by a conditional modal trajectory and the current frozen forecast."""
import argparse
import time
import torch
from .data import Episodes,ROOT,groups
from .model import phase
from .paired import Response
from .conditional_path import Memory
from .boundary_path import first_file
from .crossfit import replicas
from wake_audit.evaluate import configure


def file(d,name,seed,b):
    return ROOT/'weights'/f'modal_{d}_{name}_{seed}_b{b}.pt'


def initial_field(p,delta,action):
    if action=='drop_start':return p
    if action=='flip_start':return p+delta.flip(2)
    if action.startswith('equal_') or action=='energy':
        even=(delta+delta.flip(2))*.5;odd=delta-even
        f=p+even;v=f-f.mean(2,keepdim=True)
        axes=(2,3,4)
        odd=odd-v*((odd*v).sum(axes,keepdim=True)/v.square().sum(axes,keepdim=True).clamp_min(1.e-14))
        if action=='energy':
            length=(v+odd).square().sum(axes,keepdim=True)
            odd=v*((length/v.square().sum(axes,keepdim=True).clamp_min(1.e-16)).sqrt()-1)
        return f+(-odd if action=='equal_minus' else odd)
    return p+delta


class Modal:
    def __init__(self,d,name,seed=42,calibration_backbone=42):
        self.name=name
        self.kind='unordered' if name=='unordered' else 'ordered'
        self.memory=Memory(d,calibration_backbone,self.kind)
        self.response=Response(d,self.kind,calibration_backbone);self.system=self.response.system
        self.first=torch.load(first_file(d,self.kind,calibration_backbone,seed),map_location='cuda')['w']
        self.templates=torch.load(ROOT/'weights'/f'physical_means_{d}.pt',map_location='cuda')['means']

    def prepare(self,x,H,b,ref,group=None):
        self.h=x;self.free=x;self.s=x.square().mean((1,2,3,4)).sqrt().clamp_min(1.e-8)
        m=self.memory;a=m.state
        q=m.initialize(x,b,self.s,group,H)
        s=self.s[:,None,None,None,None]
        mean=(self.templates[m.index]*m.w[:,:,None,None,None]).sum(1)[:,:,None]*s
        def orthogonal(v):
            z=v.transpose(1,2).flatten(2)
            return (z-(z@a['basis'])@a['basis'].T).reshape_as(z).reshape(len(x),-1,2,32,64).transpose(1,2)
        outside=orthogonal(mean)
        self.background=orthogonal(x.mean(2,keepdim=True))-outside
        self.target=m.decode(q+a['mu']@a['basis']/64,self.s)+outside
        p=self.system.center(x,x,b,ref,0)
        if self.response.fixed is not None:p=b+self.response.fixed(x,x,b,0,ref[:,:,:1],p-b)
        f=self.response.bands.features(x/s,x/s,b/s,ref/s,p/s,self.kind)
        self.delta=s*self.response.residual(f,self.first,self.response.budget(x,ref,s),'ordered')
        self.p0=p;self.b0=b
        return self

    def initialize(self,x,H,exc=None,group=None):
        return self.prepare(x,H,self.system.base(x),self.system.reference(x,20,exc),group)

    def step(self,t,w,action='normal',b=None):
        if t==0:
            self.h=initial_field(self.p0,self.delta,'drop_start' if self.name=='no_pulse' else action).contiguous()
            self.free=self.b0
            return self.h,None,None
        target=self.target[:,:,t:t+20]
        if self.name=='prior':
            b=target
        elif b is None:
            b=self.system.base((self.free if self.name=='open' else self.h).contiguous())
        self.free=b
        delta=target-b
        g=w[phase(t),:,0].reshape(1,2,1,1,1)
        k=w[phase(t),:,1].reshape(1,2,1,1,1)
        self.h=(b+g*delta+k*self.background).contiguous()
        return self.h,b,delta

    @torch.inference_mode()
    def predict(self,x,H,w,action='normal'):
        self.initialize(x,H)
        return torch.cat([self.step(t,w,action)[0] for t in range(0,H,20)],2)


@torch.inference_mode()
def fit(d,names,seed,backbone,cross):
    start=time.perf_counter()
    ds=Episodes(d,'fit');cases=ds.cases(400,'fit',seed)
    models=[Modal(d,n,seed,backbone) for n in names]
    base=models[0].system
    if cross and d!='forced':raise ValueError('OOF training is only available on the forced source')
    batch_size=5 if d=='dipred' else 8
    if cross:
        aux=replicas()
        batches=[g for re in sorted({r['re'] for r in cases}) for g in groups([r for r in cases if r['re']==re],batch_size)]
    else:batches=list(groups(cases,batch_size))
    w=torch.zeros(len(models),4,2,2,device='cuda')
    moments=torch.zeros(len(models),4,2,5,device='cuda',dtype=torch.float64)
    for epoch in range(3):
        for batch in batches:
            if cross:base.base=aux[int(batch[0]['re'])]
            a=ds.load(batch,400);x=a[:,:,:20].contiguous();b0=base.base(x)
            exc=[r['group' if d=='dipred' else 'file'] for r in batch]
            reg=torch.tensor([r['re'] for r in batch],device=x.device)
            ref=base.reference(x,20,exc)
            for m in models:m.prepare(x,400,b0,ref,reg)
            for t in range(0,400,20):
                active=[i for i,m in enumerate(models) if m.name!='prior']
                issued={}
                if t and active:
                    prev=torch.cat([models[i].free if models[i].name=='open' else models[i].h for i in active])
                    issued=dict(zip(active,base.base(prev.contiguous()).split(len(batch))))
                for i,m in enumerate(models):
                    _,b,delta=m.step(t,w[i],b=issued.get(i))
                    if not t:continue
                    e=a[:,:,20+t:40+t]-b;off=m.background
                    scale=m.s.pow(-2)[:,None,None,None,None]
                    axes=(0,2,3,4)
                    def product(u,v):return ((u*v)*scale).sum(axes)
                    terms=(product(delta,delta),product(delta,off),20*product(off,off),product(delta,e),product(off,e))
                    moments[i,phase(t)]+=torch.stack(terms,-1)
        xx,xc,cc,xy,cy=moments.unbind(-1)
        gram=torch.stack((xx,xc,xc,cc),-1).reshape(*xx.shape,2,2)
        diag=gram.diagonal(dim1=-1,dim2=-2)
        reg=.04*diag+.002*diag.mean(-1,keepdim=True)+1.e-7
        w=torch.linalg.solve(gram+torch.diag_embed(reg),torch.stack((xy,cy),-1).unsqueeze(-1)).squeeze(-1).float().clamp(-.5,1.2)
        for i,name in enumerate(names):
            torch.save(dict(w=w[i].cpu(),epoch=epoch,arm=name,seed=seed,backbone=backbone,seconds=time.perf_counter()-start,
                            shared_arms=names,train_origins=len(cases)),
                       file(d,name+('_oof' if cross else ''),seed,backbone))
        print('modal',d,names,epoch,round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('domain');p.add_argument('--arms',nargs='+',default=['ordered','unordered','prior','open','no_pulse'])
    p.add_argument('--seed',type=int,default=42);p.add_argument('--backbone',type=int,default=42);p.add_argument('--crossfit',action='store_true')
    a=p.parse_args();configure('cuda');fit(a.domain,a.arms,a.seed,a.backbone,a.crossfit)
