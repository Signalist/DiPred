"""A source-conditioned linear estimate of coherent forecast discrepancies at all future leads."""
import argparse
import time
import torch
from .data import ROOT,Episodes,groups
from .lag_filter import FieldPath
from .model import phase,System
from .metrics import record,save
from wake_audit.evaluate import configure

D=16
MODES=('ordered','unordered','no_preview')


def prototype_file(d,b):
    return ROOT/'weights'/f'path_inputs_{d}_b{b}.pt'


def bank_file(d,b,mode):
    return ROOT/'weights'/f'path_bank_{d}_{mode}_b{b}.pt'


def model_file(d,mode,seed,b):
    return ROOT/'weights'/f'path_readout_{d}_{mode}_{seed}_b{b}.pt'


def encode(x,s,mu,basis):
    return (x.transpose(1,2).flatten(2)/s[:,None,None]-mu)@basis/64


@torch.inference_mode()
def prototypes(d,backbone):
    begin=time.perf_counter()
    bank=torch.load(ROOT/'weights'/f'gain_bank_{d}.pt',map_location='cuda')
    mu=bank['mean'];basis=bank['basis'];src=Episodes(d,'fit')
    system=System(d,backbone)
    collection=[]
    for i,row in enumerate(src.rows):
        a=torch.tensor(src.arrays[row['file']].copy(),device='cuda')
        # Keep each observation and issued preview paired with its actual source origin.
        starts=torch.arange(0,a.size(1)-115,8 if d=='forced' else 6,device='cuda')
        xs=[];bs=[];sc=[]
        for ix in starts.split(20):
            x=a[:,ix[:,None]+torch.arange(20,device='cuda')].transpose(0,1).contiguous()
            s=x.square().mean((1,2,3,4)).sqrt().clamp_min(1.e-8)
            xs.append(encode(x,s,mu,basis));bs.append(encode(system.base(x),s,mu,basis));sc.append(s)
        collection.append(dict(x=torch.cat(xs).half().cpu(),b=torch.cat(bs).half().cpu(),
                               scale=torch.cat(sc).cpu(),starts=starts.cpu()))
    torch.save(collection,prototype_file(d,backbone))
    print('source previews',d,backbone,sum(len(z['starts']) for z in collection),round(time.perf_counter()-begin,1),flush=True)


def signature(x,b,mode):
    if mode=='no_preview':b=x
    if mode=='unordered':
        x=x.sort(1).values;b=b.sort(1).values
    vals=[]
    for a in (x,b):
        z=a.reshape(len(a),4,5,D).mean(2)
        vals.extend([z.mean(1),.5*(z[:,3]+z[:,2]-z[:,0]-z[:,1]),.5*(z[:,3]+z[:,0]-z[:,1]-z[:,2])])
    return torch.cat(vals,1)


@torch.inference_mode()
def build(d,backbone,mode):
    start=time.perf_counter()
    src=torch.load(ROOT/'weights'/f'gain_bank_{d}.pt',map_location='cuda')
    pre=torch.load(prototype_file(d,backbone),map_location='cuda')
    signatures=[signature(a['x'].float(),a['b'].float(),mode) for a in pre]
    means=torch.stack([f.mean(0) for f in signatures])
    # Use the same units across source records and limit precision along low-energy directions.
    centered=torch.cat([f-m for f,m in zip(signatures,means)])
    sd=centered.square().mean(0).sqrt()
    sd=sd.reshape(-1,D).clamp_min(.12*sd.reshape(-1,D).amax(1,keepdim=True)+1.e-5).flatten()
    noise=(means/sd).var(0,unbiased=False).clamp(max=10)
    eye=torch.eye(len(sd),device='cuda')
    knots=torch.tensor(sorted(set([0,1,2,3,4]+list(range(5,41,2))+list(range(40,201,5))+list(range(200,1201,10)))),device='cuda')
    bank=[]
    for i,(sig,a,code) in enumerate(zip(signatures,pre,src['codes'])):
        f=(sig-means[i])/sd
        cov=f.T@f/len(f)
        # A weak source-specific geometric mismatch term tolerates neighboring operating conditions.
        metric=cov+torch.diag(.20+.20*noise)
        dist=torch.linalg.inv(metric)
        logdet=torch.linalg.slogdet(metric)[1]
        # Keep the 12 predictive-state axes with largest variance in the normalized prefix and preview.
        eig,U=torch.linalg.eigh(cov)
        U=U[:,-12:]
        z=f@U
        coords=[];levels=[]
        for t in knots.tolist():
            ids=a['starts']+20+t
            ok=ids<len(code)
            if ok.sum()<20:
                levels.append(code.float().mean(0))
                coords.append(torch.zeros(12,D,device='cuda'))
                continue
            y=code[ids[ok]].float()
            # Convert donor archive units to the RMS of each individual observed prefix.
            ratio=src['scale'][i]/a['scale'][ok]
            mu_proj=src['mean']@src['basis']/64
            y=y*ratio[:,None]+(ratio[:,None]-1)*mu_proj
            x=z[ok];xc=x-x.mean(0);yc=y-y.mean(0)
            gram=xc.T@xc
            gram.diagonal().add_(.3*len(x))
            w=torch.linalg.solve(gram,xc.T@yc)
            coords.append(w);levels.append(y.mean(0)-x.mean(0)@w)
        bank.append(dict(U=U,metric=dist,logdet=logdet,weights=torch.stack(coords),levels=torch.stack(levels)))
    coeff={k:torch.stack([v[k] for v in bank]).cpu() for k in bank[0]}
    torch.save(dict(**coeff,sig_mean=means.cpu(),sd=sd.cpu(),knots=knots.cpu(),scale=src['scale'].cpu(),
                    groups=src['groups'],basis=src['basis'].cpu(),mu=src['mean'].cpu(),mode=mode,
                    seconds=time.perf_counter()-start),bank_file(d,backbone,mode))
    print('build conditional',d,mode,round(time.perf_counter()-start,1),flush=True)


class Memory:
    def __init__(self,d,backbone,mode):
        self.state=torch.load(bank_file(d,backbone,mode),map_location='cuda')
        self.mode=mode

    def encode(self,x,s):
        return encode(x,s,self.state['mu'],self.state['basis'])

    def decode(self,z,s):
        return ((z@self.state['basis'].T)*(64*s[:,None,None])).reshape(len(s),-1,2,32,64).transpose(1,2)

    def coordinates(self,x,b,s):
        state=self.state
        f=(signature(self.encode(x,s),self.encode(b,s),self.mode)[:,None]-state['sig_mean'])/state['sd']
        z=torch.einsum('bnf,nfk->bnk',f,state['U'])
        # Bound extrapolation relative to the covariance of that donor, also at unfamiliar Re.
        mahal=torch.einsum('bnf,nfg,bng->bn',f,state['metric'],f)/f.size(-1)
        z=z/(mahal/2).clamp_min(1).sqrt()[:,:,None]
        return z,mahal

    def initialize(self,x,b,s,exclude,H):
        a=self.state;z,mahal=self.coordinates(x,b,s)
        loss=mahal+.25*a['logdet'][None]/len(a['sd'])+3*(s.log()[:,None]-a['scale'].log()).square()
        if exclude is not None:
            group=torch.tensor(a['groups'],device=x.device)
            loss=loss.masked_fill(group[None]==exclude[:,None],float('inf'))
        # Keep several plausible source dynamics when a 20-frame prefix is ambiguous.
        val,ix=loss.topk(5,largest=False)
        w=torch.softmax(-2*(val-val[:,:1])/(val[:,-1:]-val[:,:1]).clamp_min(.2),1)
        self.index=ix;self.w=w
        self.uncertainty=val
        self.initial_codes=self.estimate(z,H,capture=True)
        return self.initial_codes

    def estimate(self,z,H,capture=False):
        a=self.state;w=self.w;ix=self.index
        z=z.gather(1,ix[:,:,None].expand(-1,-1,z.size(-1)))
        stop=int(torch.searchsorted(a['knots'],H-1))+1
        kn=a['knots'][:stop]
        y=a['levels'][:,:stop][ix]+torch.einsum('bnk,bntkd->bntd',z,a['weights'][:,:stop][ix])
        ts=torch.arange(H,device=y.device)
        hi=torch.searchsorted(kn,ts).clamp(1,len(kn)-1);lo=hi-1
        weight=(ts-kn[lo])/(kn[hi]-kn[lo])
        candidates=torch.lerp(y[:,:,lo],y[:,:,hi],weight[None,None,:,None])
        center=(candidates*w[:,:,None,None]).sum(1)
        if capture:
            self.variance=((candidates-center[:,None]).square()*w[:,:,None,None]).sum(1)
        return center


class Corrector:
    def __init__(self,d,backbone,arm):
        self.arm=arm
        self.conditional=arm in ('agreement','magnitude','stage_only','flat_agreement')
        self.features_count=8 if self.conditional else 4
        self.independent=arm=='independent'
        mode=arm if arm in MODES else ('no_preview' if self.independent else 'ordered')
        self.memory=Memory(d,backbone,mode)
        self.field=FieldPath(d,backbone,self.independent)

    def initialize(self,x,H,exclude,group):
        self.x=x;self.h=x;self.s=x.square().mean((1,2,3,4)).sqrt().clamp_min(1.e-8)
        self.b0=None if self.arm in ('no_preview','independent') else self.field.system.base(x)
        self.q=self.memory.initialize(x,x if self.b0 is None else self.b0,self.s,group,H)
        self.ref=None if self.independent else self.field.system.reference(x,H,exclude)

    def step(self,t,w,action):
        m=self.memory;x=self.x;q=self.q[:,t:t+20]
        if self.independent:
            self.h=m.state['mu'].reshape(1,2,1,32,64)*self.s[:,None,None,None,None]+m.decode(q,self.s)
            return self.h,None,None
        r=self.ref[:,:,t:t+20]
        if t==0 and self.b0 is not None:
            b=self.b0;p=self.field.system.center(x,self.h,b,r,t)
            if self.field.flat is not None:p=b+self.field.flat(x,self.h,b,t,r[:,:,:1],p-b)
        else:b,p=self.field.centers(x,self.h,r,t)
        pc=m.encode(p,self.s)
        delta=q-pc;avg=delta.mean(1,keepdim=True).expand_as(delta)
        ac=delta-avg
        # Transfer an innovation on the currently issued history through the *same* source dynamics.
        if t and self.arm not in ('anchor','flat_agreement'):
            z,_=m.coordinates(self.h,b,self.s)
            local=m.estimate(z,20)
            inn=local-q
        else:inn=torch.zeros_like(q)
        iavg=inn.mean(1,keepdim=True).expand_as(inn)
        if action=='reverse':ac=ac.flip(1);inn=(inn-iavg).flip(1)+iavg
        f=torch.stack((avg,ac,iavg,inn-iavg),-1)
        if self.conditional:
            power=delta.square().mean(1,keepdim=True)
            variance=m.variance[:,t:t+20].mean(1,keepdim=True)
            if self.arm=='magnitude':
                strength=power/(power+power.mean(2,keepdim=True)+1.e-10)
            elif self.arm=='stage_only':
                strength=torch.full_like(power,t/(t+100.))
            else:strength=power/(power+variance+1.e-10)
            self.strength=strength
            f=torch.cat((f,(2*strength-1).unsqueeze(-1)*f),-1)
        out=torch.einsum('btdk,k->btd',f,w[phase(t)])
        self.h=(p+m.decode(out,self.s)).contiguous()
        return self.h,pc,f


@torch.inference_mode()
def run(d,arm,seed,backbone,role,H,crossfit=False):
    start=time.perf_counter();training=role=='fit';ds=Episodes(d,role);cases=ds.cases(H,role,seed)
    mode='ordered' if arm=='reverse' else arm
    model=Corrector(d,backbone,mode)
    key=mode+'_crossfit' if crossfit else mode
    if crossfit and d!='forced':raise ValueError('Replica calibration is defined for the forced FNO only')
    if training and crossfit:
        from .crossfit import replicas
        auxiliary=replicas()
        batches=[g for re in sorted({r['re'] for r in cases}) for g in groups([r for r in cases if r['re']==re],8)]
    else:batches=list(groups(cases,8))
    width=model.features_count
    out=[];w=torch.zeros(4,width,device='cuda')
    if not training and mode!='independent':w=torch.load(model_file(d,key,seed,backbone),map_location='cuda')['w']
    gram=torch.zeros(4,width,width,device='cuda',dtype=torch.float64);xy=torch.zeros(4,width,device='cuda',dtype=torch.float64)
    for ep in range(3 if training else 1):
        for batch in batches:
            if training and crossfit:model.field.system.base=auxiliary[int(batch[0]['re'])]
            a=ds.load(batch,H);x=a[:,:,:20].contiguous()
            exclude=[r['group' if d=='dipred' else 'file'] for r in batch] if training else None
            g=torch.tensor([r['re'] for r in batch],device=x.device) if training else None
            model.initialize(x,H,exclude,g)
            for t in range(0,H,20):
                h,center,f=model.step(t,w,arm);target=a[:,:,20+t:40+t]
                if training:
                    e=(model.memory.encode(target,model.s)-center).double().flatten()
                    f=f.double().reshape(-1,width)
                    gram[phase(t)]+=f.T@f;xy[phase(t)]+=f.T@e
                else:record(out,d,seed,role,f'cond_b{backbone}_{arm}'+('_crossfit' if crossfit else ''),batch,t,h,target)
        if training:
            diag=gram.diagonal(dim1=1,dim2=2);penalty=.08*diag+.01*diag.mean(1,keepdim=True)+1.e-8
            w=torch.linalg.solve(gram+torch.diag_embed(penalty),xy.unsqueeze(-1)).squeeze(-1).float().clamp(-1.5,1.5)
            torch.save(dict(w=w.cpu(),epoch=ep,seed=seed,backbone=backbone,seconds=time.perf_counter()-start),model_file(d,key,seed,backbone))
        print('conditional',d,arm,role,ep,round(time.perf_counter()-start,1),flush=True)
    if not training:save(out,d,role,H,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=('prototypes','bank','fit','score'))
    p.add_argument('domain',choices=('forced','dipred'));p.add_argument('--seed',type=int,default=42)
    p.add_argument('--backbone',type=int,default=42);p.add_argument('--role',choices=('dev','test'),default='dev')
    p.add_argument('--crossfit',action='store_true');p.add_argument('--horizon',type=int,default=400);p.add_argument('--arms',nargs='+',default=list(MODES))
    a=p.parse_args();configure('cuda')
    if a.task=='prototypes':prototypes(a.domain,a.backbone)
    elif a.task=='bank':
        for mode in a.arms:build(a.domain,a.backbone,mode)
    else:
        for arm in a.arms:run(a.domain,arm,a.seed,a.backbone,'fit' if a.task=='fit' else a.role,a.horizon,a.crossfit)
