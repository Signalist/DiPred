"""Propagate a legally estimated first-block innovation using source conditional lag covariance."""
import argparse
import time
import torch
from .data import Episodes,ROOT,groups
from .model import phase
from .paired import Response,weights_file
from .conditional_path import Memory,signature,prototype_file,bank_file
from .lag_filter import FieldPath
from .metrics import record,save
from wake_audit.evaluate import configure
from .crossfit import replicas

D=16


def bankname(d,b,mode):
    return ROOT/'weights'/f'innovation_bank_{d}_{mode}_b{b}.pt'


def filename(d,b,mode,seed):
    return ROOT/'weights'/f'innovation_{d}_{mode}_{seed}_b{b}.pt'


def compress(a,mode):
    if mode=='unordered':a=a.sort(1).values
    return a.reshape(len(a),4,5,D).mean(2).flatten(1)


@torch.inference_mode()
def build(d,backbone,mode):
    st=time.perf_counter();bank=torch.load(bank_file(d,backbone,mode),map_location='cuda')
    raw=torch.load(ROOT/'weights'/f'gain_bank_{d}.pt',map_location='cuda')
    pre=torch.load(prototype_file(d,backbone),map_location='cuda')
    all_features=[];target_data=[]
    mu=bank['mu']@bank['basis']/64
    for i,(code,a) in enumerate(zip(raw['codes'],pre)):
        sig=signature(a['x'].float(),a['b'].float(),mode)
        z=((sig-bank['sig_mean'][i])/bank['sd'])@bank['U'][i]
        q=bank['levels'][i]+torch.einsum('nk,tkd->ntd',z,bank['weights'][i])
        times=torch.arange(20,device='cuda')
        hi=torch.searchsorted(bank['knots'],times).clamp_min(1);lo=hi-1
        frac=(times-bank['knots'][lo])/(bank['knots'][hi]-bank['knots'][lo])
        q0=torch.lerp(q[:,lo],q[:,hi],frac[None,:,None])
        ids=a['starts'][:,None]+20+times
        ratio=raw['scale'][i]/a['scale']
        truth=code[ids].float()*ratio[:,None,None]+(ratio[:,None,None]-1)*mu
        f=compress(truth-q0,mode)
        all_features.append(f)
        target_data.append((a['starts'],ratio,code,q))
    sd=torch.cat(all_features).square().mean(0).sqrt()
    sd=sd.reshape(4,D).clamp_min(.12*sd.reshape(4,D).amax(1,keepdim=True)+1.e-6).flatten()
    states=[];axes=[]
    for f,(starts,ratio,code,q) in zip(all_features,target_data):
        g=f/sd
        cov=g.T@g/len(g)
        _,u=torch.linalg.eigh(cov)
        u=u[:,-10:];z=g@u;axes.append(u)
        coeff=[]
        for j,t in enumerate(bank['knots'].tolist()):
            idx=starts+20+t;ok=idx<len(code)
            if ok.sum()<20:
                coeff.append(torch.zeros(10,D,device=g.device));continue
            y=code[idx[ok]].float()*ratio[ok,None]+(ratio[ok,None]-1)*mu-q[ok,j]
            zz=z[ok]
            gram=zz.T@zz
            gram.diagonal().add_(.5*len(zz))
            coeff.append(torch.linalg.solve(gram,zz.T@y))
        states.append(torch.stack(coeff))
    torch.save(dict(sd=sd.cpu(),U=torch.stack(axes).cpu(),transfer=torch.stack(states).cpu(),seconds=time.perf_counter()-st),
               bankname(d,backbone,mode))
    print('innovation bank',d,mode,round(time.perf_counter()-st,1),flush=True)


class Path:
    def __init__(self,d,backbone,arm,pilot_seed=42):
        self.d=d;self.arm=arm
        mode='unordered' if arm=='unordered' else 'ordered'
        self.mode=mode
        self.memory=Memory(d,backbone,mode)
        self.response=Response(d,mode,backbone)
        self.field=FieldPath(d,backbone)
        self.field.system=self.response.system
        self.field.flat=self.response.fixed
        # Only stage zero is used. It never sees a predicted history as an observation.
        self.initw=torch.load(weights_file(d,mode,pilot_seed,42),map_location='cuda')['weights'][0]
        self.transfer=torch.load(bankname(d,backbone,mode),map_location='cuda')

    def base(self,b,r,t):
        p=self.field.system.center(self.x,self.h,b,r,t)
        if self.field.flat is not None:p=b+self.field.flat(self.x,self.h,b,t,r[:,:,:1],p-b)
        return p

    def initialize(self,x,H,exclude,group,action):
        self.x=x;self.h=x
        m=self.memory
        s=x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1.e-8)
        self.s=s.flatten()
        self.ref=self.field.system.reference(x,H,exclude)
        r=self.ref[:,:,:20]
        b=self.field.system.base(x);p=self.base(b,r,0)
        z=self.response.bands.features(x/s,x/s,b/s,r/s,p/s,self.mode)
        d0=s*self.response.residual(z,self.initw,self.response.budget(x,r,s),'ordered')
        if action=='reverse':d0=d0.flip(2)
        if self.arm=='no_pulse':d0=torch.zeros_like(d0)
        if self.arm=='half':d0=d0*.5
        self.v0=p+d0
        self.q=m.initialize(x,b,self.s,group,H)
        bank=m.state;ids=m.index;wt=m.w;tr=self.transfer
        if self.arm=='carry_only':self.v0=p
        signal=m.encode(p+d0,self.s)
        # A separate conditional innovation for each plausible training dynamics.
        latent,_=m.coordinates(x,b,self.s)
        z=latent.gather(1,ids[:,:,None].expand(-1,-1,latent.size(-1)))
        kn=bank['knots'];loc=int(torch.searchsorted(kn,19))+1
        q0=bank['levels'][:,:loc][ids]+torch.einsum('bnk,bntkd->bntd',z,bank['weights'][:,:loc][ids])
        ts=torch.arange(20,device=x.device)
        hi=torch.searchsorted(kn,ts).clamp_min(1);lo=hi-1
        q0=torch.lerp(q0[:,:,lo],q0[:,:,hi],((ts-kn[lo])/(kn[hi]-kn[lo]))[None,None,:,None])
        err=(signal[:,None]-q0).reshape(-1,20,D)
        g=(compress(err,self.mode)/tr['sd']).reshape(len(x),-1,4*D)
        state=torch.einsum('bnf,bnfk->bnk',g,tr['U'][ids])
        limit=int(torch.searchsorted(kn,H-1))+1
        change=torch.einsum('bnk,bntkd->bntd',state,tr['transfer'][:,:limit][ids])
        ts=torch.arange(H,device=x.device)
        hi=torch.searchsorted(kn,ts).clamp_min(1);lo=hi-1
        change=torch.lerp(change[:,:,lo],change[:,:,hi],((ts-kn[lo])/(kn[hi]-kn[lo]))[None,None,:,None])
        self.change=(wt[:,:,None,None]*change).sum(1)
        if self.arm=='no_carry':self.change.zero_()
        self.b0=b

    def step(self,t,w):
        if t==0:
            self.h=self.v0.contiguous()
            return self.h,None,None
        b=self.field.system.base(self.h);p=self.base(b,self.ref[:,:,t:t+20],t)
        m=self.memory
        pc=m.encode(p,self.s)
        mismatch=self.q[:,t:t+20]-pc
        carry=self.change[:,t:t+20]
        native=m.encode(b,self.s)-pc
        if self.arm=='no_current':native=torch.zeros_like(native)
        f=[]
        for v in (mismatch,carry,native):
            level=v.mean(1,keepdim=True).expand_as(v)
            f.extend((level,v-level))
        f=torch.stack(f,-1)
        self.h=(p+m.decode(torch.einsum('btdk,k->btd',f,w[phase(t)]),self.s)).contiguous()
        return self.h,pc,f


@torch.inference_mode()
def run(d,arm,seed,b,role,H,cross):
    start=time.perf_counter();fit=role=='fit'
    ds=Episodes(d,role);cases=ds.cases(H,role,seed)
    mode='ordered' if arm=='reverse' else arm
    path=Path(d,b,mode)
    key=mode+('_oof' if cross else '')
    if cross and d!='forced':raise ValueError('OOF calibration needs the forced FNO replicas')
    if cross and fit:
        aux=replicas()
        batches=[g for re in sorted({r['re'] for r in cases}) for g in groups([r for r in cases if r['re']==re],8)]
    else:batches=list(groups(cases,8))
    out=[];w=torch.zeros(4,6,device='cuda')
    if not fit:w=torch.load(filename(d,b,key,seed),map_location='cuda')['w']
    gram=torch.zeros(4,6,6,device='cuda',dtype=torch.float64);xy=torch.zeros(4,6,device='cuda',dtype=torch.float64)
    for ep in range(3 if fit else 1):
        for batch in batches:
            if cross and fit:path.field.system.base=aux[int(batch[0]['re'])]
            a=ds.load(batch,H);x=a[:,:,:20].contiguous()
            exclude=[r['group' if d=='dipred' else 'file'] for r in batch] if fit else None
            g=torch.tensor([r['re'] for r in batch],device=x.device) if fit else None
            path.initialize(x,H,exclude,g,arm)
            for t in range(0,H,20):
                h,center,f=path.step(t,w);target=a[:,:,20+t:40+t]
                if fit and t>0:
                    e=(path.memory.encode(target,path.s)-center).double().flatten()
                    f=f.double().reshape(-1,6)
                    gram[phase(t)]+=f.T@f;xy[phase(t)]+=f.T@e
                elif not fit:record(out,d,seed,role,f'innovation_b{b}_{arm}'+('_oof' if cross else ''),batch,t,h,target)
        if fit:
            diag=gram.diagonal(dim1=1,dim2=2);pen=.12*diag+.02*diag.mean(1,keepdim=True)+1.e-7
            w=torch.linalg.solve(gram+torch.diag_embed(pen),xy.unsqueeze(-1)).squeeze(-1).float().clamp(-1.25,1.25)
            torch.save(dict(w=w.cpu(),epoch=ep,seed=seed,backbone=b,seconds=time.perf_counter()-start),filename(d,b,key,seed))
        print('innovation',d,arm,role,ep,round(time.perf_counter()-start,1),flush=True)
    if not fit:save(out,d,role,H,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=('bank','fit','score'));p.add_argument('domain',choices=('forced','dipred'))
    p.add_argument('--seed',type=int,default=42);p.add_argument('--backbone',type=int,default=42)
    p.add_argument('--arms',nargs='+',default=['ordered','unordered']);p.add_argument('--role',choices=('dev','test'),default='dev')
    p.add_argument('--horizon',type=int,default=400);p.add_argument('--crossfit',action='store_true')
    a=p.parse_args();configure('cuda')
    if a.task=='bank':
        for mode in a.arms:build(a.domain,a.backbone,mode)
    else:
        for arm in a.arms:run(a.domain,arm,a.seed,a.backbone,'fit' if a.task=='fit' else a.role,a.horizon,a.crossfit)
