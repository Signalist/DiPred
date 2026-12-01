"""Estimate pathwise phase and amplitude error in a source oscillation plane."""
import argparse
import math
import time
import torch
from .data import ROOT,Episodes,groups
from .lag_filter import FieldPath
from .model import phase
from .metrics import record,save
from wake_audit.evaluate import configure

D=16
M=3
COUNT=96


def design(angle):
    k=torch.arange(1,M+1,device=angle.device)
    a=angle[...,None]*k
    return torch.cat((torch.ones_like(a[...,:1]),a.cos(),a.sin()),-1)


def build(d):
    library=torch.load(ROOT/'weights'/f'gain_bank_{d}.pt',map_location='cuda')
    harmonics=[];omegas=[];fractions=[]
    for seq in library['codes']:
        z=seq.float().double()
        t=torch.arange(len(z),device=z.device,dtype=z.dtype)
        a=z-z.mean(0)
        spec=torch.fft.rfft(a,dim=0).abs().square().sum(1)
        peak=spec[2:len(z)//8].argmax()+2
        candidates=(peak+torch.linspace(-.6,.6,41,device=z.device))*2*math.pi/len(z)
        theta=candidates[:,None]*t
        bases=torch.stack((theta.cos(),theta.sin()),-1)
        bases-=bases.mean(1,keepdim=True)
        # Score each frequency by variance explained after fitting both quadratures.
        co=torch.linalg.solve(bases.transpose(1,2)@bases,bases.transpose(1,2)@a)
        selected=(bases@co).square().sum((1,2)).argmax()
        omega=candidates[selected]
        f=design(omega*t)
        params=torch.linalg.solve(f.T@f,f.T@z)
        fractions.append(float(1-(z-f@params).square().sum()/a.square().sum()))
        harmonics.append(params.float());omegas.append(omega.float())
    torch.save(dict(coeff=torch.stack(harmonics).cpu(),omega=torch.stack(omegas).cpu(),fraction=fractions,
               scale=library['scale'].cpu(),basis=library['basis'].cpu(),mu=library['mean'].cpu(),files=library['files'],
               groups=library['groups']),ROOT/'weights'/f'orbits_{d}.pt')


class Orbits:
    def __init__(self,d):
        v=torch.load(ROOT/'weights'/f'orbits_{d}.pt',map_location='cuda')
        self.coeff=v['coeff'];self.omega=v['omega'];self.sc=v['scale']
        self.basis=v['basis'];self.mean=v['mu']
        self.group=torch.tensor(v['groups'],device=self.sc.device)
        self.phase=torch.arange(COUNT,device=self.sc.device)*2*math.pi/COUNT
        self.des=[]
        for t in (torch.arange(-19,1,device=self.sc.device),torch.arange(1,21,device=self.sc.device)):
            angle=self.phase[None,:,None]+self.omega[:,None,None]*t
            self.des.append(torch.einsum('fkth,fhd->fktd',design(angle),self.coeff))
        self.sectors=torch.arange(20,device=self.sc.device).reshape(4,5)

    def encode(self,v,s):
        return (v.transpose(1,2).flatten(2)/s[:,None,None]-self.mean)@self.basis/64

    def decode(self,z,s):
        return ((z@self.basis.T)*(s[:,None,None]*64)).reshape(len(s),-1,2,32,64).transpose(1,2)

    def signature(self,z,mode):
        if mode=='unordered':z=z.sort(-2).values
        avg=z.mean(-2)
        four=z.reshape(*z.shape[:-2],4,5,D).mean(-2)
        return avg,(four[...,3,:]+four[...,2,:]-four[...,1,:]-four[...,0,:])*.5,(four[...,3,:]+four[...,0,:]-four[...,2,:]-four[...,1,:])*.5

    def match(self,x,b,s,mode,exclude):
        scores=0
        for query,template,importance in ((x,self.des[0],1.),(b,self.des[1],.45)):
            if query is None:continue
            sig=self.signature(self.encode(query,s),mode)
            tmp=self.signature(template,mode)
            for i,(a,z) in enumerate(zip(sig,tmp)):
                # Field levels, signed velocity and curvature have different physical units.
                # Normalize each descriptor against variation across source states.
                energy=(z-z.mean((0,1))).square().sum(-1).mean().clamp_min(1.e-7)
                w=(1.,.7,.15)[i]
                scores=scores+importance*w*torch.cdist(a,z.flatten(0,1)).square().reshape(len(x),len(z),COUNT)/energy
        scores=scores+4*(s.log()[:,None,None]-self.sc.log()[None,:,None]).square()
        if exclude is not None:
            scores=scores.masked_fill(exclude[:,None,None]==self.group[None,:,None],float('inf'))
        val,ids=scores.flatten(1).topk(64,largest=False)
        # Soft averaging represents indistinguishable initial phases across source conditions.
        wt=torch.softmax(-3*(val-val[:,:1])/(val[:,-1:]-val[:,:1]).clamp_min(.03),1)
        return ids//COUNT,self.phase[ids%COUNT],wt

    def path(self,m,H):
        ids,angle,w=m
        t=torch.arange(1,H+1,device=w.device)
        # Cache harmonic curves and their signed derivatives for the whole physical time horizon.
        q=[];tangent=[];radial=[]
        for j in range(0,H,100):
            a=angle[:,:,None]+self.omega[ids][:,:,None]*t[j:j+100]
            k=torch.arange(1,M+1,device=w.device)
            angle_k=a[:,:,:,None]*k
            c,s=angle_k.cos(),angle_k.sin()
            params=self.coeff[ids]*w[:,:,None,None]
            ac=torch.einsum('bnth,bnhd->btd',torch.cat((c,s),-1),params[:,:,1:])
            dq=torch.einsum('bnth,bnhd->btd',torch.cat((-k*s,k*c),-1),params[:,:,1:])
            q.append(ac+params[:,:,0].sum(1)[:,None]);radial.append(ac);tangent.append(dq)
        return tuple(torch.cat(v,1) for v in (q,tangent,radial))


def project(residual,direction):
    # One signed phase displacement must explain all leads, not a separate scale at each frame.
    return direction*((direction*residual).sum((1,2),keepdim=True)/direction.square().sum((1,2),keepdim=True).clamp_min(1.e-9)).clamp(-3,3)


class Predictor:
    def __init__(self,d,mode,backbone,orbits):
        self.mode=mode;self.field=FieldPath(d,backbone,mode=='independent');self.orbits=orbits

    def initialize(self,x,H,exclude,group):
        self.x=x;self.h=x;self.s=x.square().mean((1,2,3,4)).sqrt().clamp_min(1.e-7)
        self.b0=None if self.mode in ('independent','no_preview') else self.field.system.base(x)
        self.paths=self.orbits.path(self.orbits.match(x,self.b0,self.s,self.mode,group),H)
        self.ref=None if self.mode=='independent' else self.field.system.reference(x,H,exclude)

    def step(self,t,w,action):
        x=self.x;s=self.s;model=self.orbits
        q,dq,rad=(a[:,t:t+20] for a in self.paths)
        if self.mode=='independent':
            mc=self.orbits.mean.reshape(1,2,1,32,64)*self.s[:,None,None,None,None]
            self.h=mc+model.decode(q,s)
            return self.h,None,None
        r=self.ref[:,:,t:t+20]
        if t==0 and self.b0 is not None:
            b=self.b0
            p=self.field.system.center(x,self.h,b,r,t)
            if self.field.flat is not None:p=b+self.field.flat(x,self.h,b,t,r[:,:,:1],p-b)
        else:b,p=self.field.centers(x,self.h,r,t)
        base=model.encode(p,s)
        discrepancy=q-base
        level=discrepancy.mean(1,keepdim=True).expand_as(q)
        ac=discrepancy-level
        # Remove radial contamination from the time tangent before projecting phase errors.
        dq=dq-project(dq,rad)
        ph=project(discrepancy,dq)
        amp=project(discrepancy,rad)
        if self.mode=='diagonal':
            # Independent lead projections retain the same directions and number of fitted gains.
            def local(d):
                return d*((d*discrepancy).sum(2,keepdim=True)/d.square().sum(2,keepdim=True).clamp_min(1.e-9)).clamp(-3,3)
            ph=local(dq);amp=local(rad)
        if self.mode=='mixed':
            ph=project(discrepancy,dq.roll(7,1));amp=project(discrepancy,rad.roll(7,1))
        if action=='reverse':ph=-ph
        if action=='no_phase' or self.mode=='amplitude':ph=torch.zeros_like(ph)
        f=torch.stack((level,ac,amp,ph),-1)
        e=torch.einsum('btdk,k->btd',f,w[phase(t)])
        self.h=(p+model.decode(e,s)).contiguous()
        return self.h,base,f


def path(d,mode,seed,backbone):
    return ROOT/'weights'/f'orbit_{d}_{mode}_{seed}_b{backbone}.pt'


@torch.inference_mode()
def run(d,arm,seed,backbone,role,H):
    start=time.perf_counter();training=role=='fit'
    ds=Episodes(d,role);cases=ds.cases(H,role,seed)
    orbits=Orbits(d)
    mode='joint' if arm in ('reverse','no_phase') else arm
    model=Predictor(d,mode,backbone,orbits)
    out=[];w=torch.zeros(4,4,device='cuda')
    if not training and mode!='independent':w=torch.load(path(d,mode,seed,backbone),map_location='cuda')['w']
    gram=torch.zeros(4,4,4,device='cuda',dtype=torch.float64);xy=torch.zeros(4,4,device='cuda',dtype=torch.float64)
    for epoch in range(3 if training else 1):
        for batch in groups(cases,8):
            a=ds.load(batch,H);x=a[:,:,:20].contiguous()
            exc=[r['group' if d=='dipred' else 'file'] for r in batch] if training else None
            reg=torch.tensor([r['re'] for r in batch],device='cuda') if training else None
            model.initialize(x,H,exc,reg)
            for t in range(0,H,20):
                h,base,f=model.step(t,w,arm);truth=a[:,:,20+t:40+t]
                if training:
                    err=(orbits.encode(truth,model.s)-base).double().flatten()
                    feats=f.double().reshape(-1,4)
                    gram[phase(t)]+=feats.T@feats
                    xy[phase(t)]+=feats.T@err
                else:record(out,d,seed,role,f'orbit_b{backbone}_{arm}',batch,t,h,truth)
        if training:
            diag=gram.diagonal(dim1=1,dim2=2)
            penalty=.1*diag+.01*diag.mean(1,keepdim=True)+1.e-8
            w=torch.linalg.solve(gram+torch.diag_embed(penalty),xy.unsqueeze(-1)).squeeze(-1).float().clamp(-1.5,1.5)
            torch.save(dict(w=w.cpu(),epoch=epoch,mode=mode,seed=seed,backbone=backbone,seconds=time.perf_counter()-start),
                       path(d,mode,seed,backbone))
        print('orbit',d,arm,role,epoch,round(time.perf_counter()-start,1),flush=True)
    if not training:save(out,d,role,H,seed)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('task',choices=('bank','fit','score'));a.add_argument('domain',choices=('dipred','forced'))
    a.add_argument('--arms',nargs='+',default=['joint','diagonal','unordered','amplitude','no_preview'])
    a.add_argument('--seed',type=int,default=42);a.add_argument('--backbone',type=int,default=42)
    a.add_argument('--role',choices=('dev','test'),default='dev');a.add_argument('--horizon',type=int,default=400)
    v=a.parse_args();configure('cuda')
    if v.task=='bank':build(v.domain)
    else:
        for arm in v.arms:
            run(v.domain,arm,v.seed,v.backbone,'fit' if v.task=='fit' else v.role,v.horizon)
