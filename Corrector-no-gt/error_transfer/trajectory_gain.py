"""Joint block error regression, regularized by the spread of local source continuations."""
import argparse
import math
import time
import numpy as np
import torch
from .data import Episodes,ROOT,groups
from .lag_filter import FieldPath
from .metrics import record,save
from .model import phase
from wake_audit.evaluate import configure

DIM=16
KNOTS=4
SIZE=DIM*KNOTS
ALL=('joint','separate','shared','misordered')


def wpath(d,mode,seed,backbone):
    return ROOT/'weights'/f'gain_{d}_{mode}_{seed}_b{backbone}.pt'


def new_bank(d):
    src=Episodes(d,'fit')
    fields=[];scales=[]
    for row in src.rows:
        a=torch.tensor(src.arrays[row['file']][:,::20].copy(),device='cuda').transpose(0,1).flatten(1)
        s=a.square().mean().sqrt().clamp_min(1.e-8)
        fields.append(a/s);scales.append(s)
    sample=torch.cat(fields);mu=sample.mean(0)
    torch.manual_seed(791)
    _,_,v=torch.pca_lowrank(sample-mu,q=32,center=False,niter=4)
    basis=v[:,:DIM].contiguous()
    codes=[]
    for row,s in zip(src.rows,scales):
        a=torch.tensor(src.arrays[row['file']].copy(),device='cuda').transpose(0,1).flatten(1)
        codes.append((((a/s-mu)@basis)/64).half().cpu())
    state=dict(basis=basis.cpu(),mean=mu.cpu(),scale=torch.stack(scales).cpu(),codes=codes,
               files=[r['file'] for r in src.rows],groups=[r['re'] for r in src.rows])
    torch.save(state,ROOT/'weights'/f'gain_bank_{d}.pt')


def knots(a):
    return a.reshape(*a.shape[:-2],KNOTS,5,DIM).mean(-2)


class Library:
    def __init__(self,d):
        st=torch.load(ROOT/'weights'/f'gain_bank_{d}.pt',map_location='cuda')
        self.basis=st['basis'];self.mean=st['mean'];self.scale=st['scale'];self.groups=st['groups']
        self.desc=[];self.library=[];self.index=[]
        for i,c in enumerate(st['codes']):
            starts=torch.arange(0,len(c)-39,4,device=c.device)
            traj=c[starts[:,None]+torch.arange(40,device=c.device)]
            self.desc.append(knots(traj[:,:20].float()).flatten(1))
            self.library.append(traj[:,20:])
            self.index.append(torch.full_like(starts,i))
        self.desc=torch.cat(self.desc);self.library=torch.cat(self.library)
        self.index=torch.cat(self.index)
        self.ranges=[(self.index==i).nonzero().flatten() for i in range(len(self.groups))]
        self.transitions=knots(self.library.float()).flatten(1)
        self.file_group=torch.tensor(self.groups,device=self.desc.device)
        t=(torch.arange(20,device=self.desc.device)-2)/5
        self.interp=(1-(t[:,None]-torch.arange(KNOTS,device=t.device)).abs()).clamp_min(0)
        self.interp=self.interp/self.interp.sum(1,keepdim=True)

    def encode(self,z,scale):
        return ((z.transpose(1,2).flatten(2)/scale[:,None,None]-self.mean)@self.basis)/64

    def decode(self,z,scale):
        return ((z@self.basis.T)*(scale[:,None,None]*64)).reshape(len(z),-1,2,32,64).transpose(1,2)

    def query(self,h,scale,exclude):
        query=knots(self.encode(h,scale)).flatten(1)
        ds=torch.cdist(query,self.desc).square()/KNOTS
        ds+=1.8*(scale.log()[:,None]-self.scale[self.index].log()[None]).square()
        if exclude is not None:
            ds=ds.masked_fill(self.file_group[self.index][None]==exclude[:,None],float('inf'))
        # Keep several source records represented even when many overlapping windows are near duplicates.
        short=[]
        for ids in self.ranges:
            short.append(ids[ds.index_select(1,ids).topk(8,largest=False).indices])
        short=torch.cat(short,1)
        dist,at=ds.gather(1,short).topk(48,largest=False)
        ix=short.gather(1,at)
        w=torch.softmax(-2*(dist-dist[:,:1])/(dist[:,-1:]-dist[:,:1]).clamp_min(.0001),1)
        z=self.transitions[ix]
        q=(w[:,:,None]*z).sum(1)
        center=z-q[:,None]
        spread=center.transpose(1,2)@(w[:,:,None]*center)
        curve=(w[:,:,None,None]*self.library[ix].float()).sum(1)
        return q,spread,curve

    def correction(self,delta,scale):
        curve=self.interp@delta.reshape(-1,KNOTS,DIM)
        return self.decode(curve,scale)


class Moment:
    def __init__(self):
        self.xx=torch.zeros(4,SIZE,SIZE,device='cuda',dtype=torch.float64)
        self.yx=torch.zeros_like(self.xx); self.spread=torch.zeros_like(self.xx)
        self.n=torch.zeros(4,1,1,device='cuda',dtype=torch.float64)

    def add(self,t,z,e,local):
        z,e=z.double(),e.double();j=phase(t)
        self.xx[j]+=z.T@z;self.yx[j]+=e.T@z
        self.spread[j]+=local.double().sum(0);self.n[j]+=len(z)

    def state(self):
        return tuple((a/self.n).float() for a in (self.xx,self.yx,self.spread))


class Gain:
    def __init__(self,d,mode,backbone,bank):
        self.field=FieldPath(d,backbone,mode=='independent')
        self.bank=bank;self.mode=mode
        ix=torch.arange(SIZE,device='cuda')//DIM
        self.mask=(ix[:,None]==ix[None,:]).float()
        self.perm=(torch.tensor([2,0,3,1],device='cuda')[:,None]*DIM+torch.arange(DIM,device='cuda')).flatten()

    def residual(self,t,z,local,state):
        j=phase(t);xx,yx,sp=[a[j] for a in state]
        if self.mode=='shared':local=sp.expand_as(local)
        xx=xx.unsqueeze(0)+.5*local
        if self.mode=='separate':
            xx=xx*self.mask;yx=yx*self.mask
        if self.mode=='misordered':
            xx=xx[:,self.perm][:,:,self.perm];yx=yx[self.perm][:,self.perm]
        # Shrink each mode in its own physical units, with a floor shared across modes.
        v=xx.diagonal(dim1=-2,dim2=-1)
        penalty=.12*v+.015*v.mean(1,keepdim=True)+1.e-9
        fit=torch.linalg.solve(xx+torch.diag_embed(penalty),z.unsqueeze(-1))
        pred=(yx@fit).squeeze(-1)
        # Unsupported rotations cannot create a correction larger than the full observed discrepancy.
        cap=z.norm(dim=1)/pred.norm(dim=1).clamp_min(1.e-10)
        return pred*cap.clamp(max=1)[:,None]

    def step(self,x,h,r,t,scale,exclude,state):
        q,local,curve=self.bank.query(h,scale,exclude)
        if self.mode=='independent':
            initial_bar=x.mean(2,keepdim=True)
            init=self.bank.encode(initial_bar,scale)
            return initial_bar+self.bank.decode(curve-init,scale),None
        b,p=self.field.centers(x,h,r,t)
        center=knots(self.bank.encode(p,scale)).flatten(1)
        z=q-center
        if state is None:v=p
        else:v=p+self.bank.correction(self.residual(t,z,local,state),scale)
        return v.contiguous(),(center,z,local)


@torch.inference_mode()
def run(d,mode,seed,backbone,role,H):
    start=time.perf_counter();training=role=='fit'
    ds=Episodes(d,role);cases=ds.cases(H,role,seed)
    bank=Library(d);model=Gain(d,mode,backbone,bank)
    dest=wpath(d,mode,seed,backbone)
    state=None
    if not training and mode!='independent':
        state=torch.load(dest,map_location='cuda')['moments']
    if training:m=Moment()
    out=[]
    for epoch in range(3 if training else 1):
        for batch in groups(cases,8):
            a=ds.load(batch,H);x=a[:,:,:20].contiguous();h=x
            exc=[r['group' if d=='dipred' else 'file'] for r in batch] if training else None
            exreg=torch.tensor([r['re'] for r in batch],device='cuda') if training else None
            scale=x.square().mean((1,2,3,4)).sqrt().clamp_min(1.e-8)
            ref=None if mode=='independent' else model.field.system.reference(x,H,exc)
            for t in range(0,H,20):
                r=None if ref is None else ref[:,:,t:t+20]
                h,info=model.step(x,h,r,t,scale,exreg,state)
                target=a[:,:,20+t:40+t]
                if training:
                    center,z,local=info
                    e=knots(bank.encode(target,scale)).flatten(1)-center
                    m.add(t,z,e,local)
                else:record(out,d,seed,role,f'gain_b{backbone}_{mode}',batch,t,h,target)
        if training:
            state=m.state()
            torch.save(dict(moments=tuple(v.cpu() for v in state),mode=mode,seed=seed,backbone=backbone,
                            epoch=epoch,origins=len(cases),seconds=time.perf_counter()-start),dest)
        print('gain',d,mode,role,epoch,round(time.perf_counter()-start,1),flush=True)
    if not training:save(out,d,role,H,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=('bank','fit','score'))
    p.add_argument('domain',choices=('dipred','forced'))
    p.add_argument('--arms',nargs='+',choices=ALL+('independent',),default=['joint','separate','shared','misordered'])
    p.add_argument('--seed',type=int,default=42);p.add_argument('--backbone',type=int,default=42)
    p.add_argument('--role',choices=('dev','test'),default='dev');p.add_argument('--horizon',type=int,default=400)
    a=p.parse_args();configure('cuda')
    if a.task=='bank':new_bank(a.domain)
    else:
        for arm in a.arms:
            if arm=='independent' and a.task=='fit':raise ValueError('independent has no readout to fit')
            run(a.domain,arm,a.seed,a.backbone,'fit' if a.task=='fit' else a.role,a.horizon)
