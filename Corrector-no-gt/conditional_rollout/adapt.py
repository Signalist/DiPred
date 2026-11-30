"""Control how much of a prefix-conditioned coherent residual enters the next model history."""
import argparse
import json
import time
import numpy as np
import torch
from long_piv import backbone
from reliability.backbone import configure
from .data import WEIGHTS,OUT,array,dataset,save
from .center import unit
from .memory import flatten,unflatten
from .policy import stage
from .source import Adapted,tensors

MODES={'adapt':('ordered','state'),'adaptlead':('ordered','lead'),'adaptfixed':('ordered','fixed'),
       'adaptblend':('ordered','blend'),'level':('level','state'),'sym':('sym','state'),
       'clockonly':('clock','state'),'openfit':('ordered','open')}
class Plan:
    def __init__(self,x,source,horizon,exclude=None,kinds=('ordered',)):
        self.x=x;cfg=tensors() if source is None else source
        m=Adapted(x,*cfg,exclude=exclude);self.support=m.support;self.misfit=m.misfit
        self.basis=m.basis[:,0].contiguous();self.unit=m.speed
        self.spread=((m.omega-(m.omega*m.w).sum(1,keepdim=True)).square()*m.w).sum(1).sqrt()/(m.omega*m.w).sum(1)
        self.paths={a:[] for a in kinds};self.horizon=horizon
        self.ref=m.ref
        self.prefix_reference=m.clock_field(torch.arange(-19,1,device=x.device),m.damp)+m.memory[:,:,:2].sum(2).reshape(len(x),2,1,32,64)
        memories={}
        for kind in kinds:
            variant='level' if kind in ('sym','level') else 'ordered'
            memories[kind]=(m.prefix_memory(m.damp,kind) if kind in ('reverse_prefix','shuffle_prefix') else m.memory,cfg[3][variant])
        for t in range(0,horizon,80):
            lead=torch.arange(t+1,min(t+81,horizon+1),device=x.device)
            clock=m.clock_field(lead,m.damp)
            from .source import knots
            l,r,a=knots(lead)
            design=m.phase_design(lead)
            for name in kinds:
                fields,k=memories[name]
                weight=k[:,l]*(1-a)[None,:,None,None]+k[:,r]*a[None,:,None,None]
                g=torch.einsum('ctij,nti->nctj',weight,design)
                e=(g@fields).reshape(len(x),2,len(lead),32,64)
                if name=='sym':
                    # Same inputs and coefficient count; no ordered evolution. Persistence of the
                    # prefix mean is allowed to decay using the source-only reference reliability.
                    damp=m.damp[((lead-1)//20),0][None,None,:,None,None]
                    pred=m.ref+damp*(x.mean(2,keepdim=True)-m.ref)
                elif name=='clock':pred=clock
                else:pred=clock+e
                self.paths[name].append(pred)
        self.paths={k:torch.cat(v,2).contiguous() for k,v in self.paths.items()}

def gains():
    k=torch.zeros(5,4,4,device='cuda')
    k[:,:,0]=torch.tensor([.15,.15,.12,.12],device='cuda')
    return k

def correct(b,ref,basis,u,misfit,spread,support,k,t,setting='state',intervention='ordered',detail=False):
    err=ref-b
    flat=flatten(err)
    modal=unflatten((flat@basis)@basis.transpose(1,2))
    other=err-modal
    mm=modal.mean(2,keepdim=True);om=other.mean(2,keepdim=True)
    v=(mm,modal-mm,om,other-om)
    # All covariates are available before release, including the current discrepancy.
    size=flat.square().mean((1,2)).add(1e-15).sqrt()/u
    x=torch.stack([torch.ones_like(u),(misfit/.15-1).clamp(-1,2),(size/.25-1).clamp(-1,2),
                   (spread/.05-1).clamp(-1,2)],1)
    idx=0 if setting=='fixed' else stage(t)
    g=x@k[idx].T if setting in ('state','open','blend') else k[idx,:,0].expand(len(b),4)
    if setting=='blend':g=g[:,:1].expand(-1,4)
    g=g.clamp(-.5,1.25)
    if intervention!='unconditional':g=g*support[:,None]
    if intervention=='locked':
        g=g*g.new_tensor([0,1,0,1])
    if intervention=='block':
        g=g*g.new_tensor([1,0,1,0])
    terms=[p*s[:,None,None,None,None] for p,s in zip(v,g.unbind(1))]
    center=b+terms[0]+terms[2]
    dyn=terms[1]+terms[3]
    if intervention=='within_reverse':dyn=dyn.flip(2)
    if intervention=='within_shuffle':dyn=dyn[:,:,[7,14,1,18,5,12,3,16,9,0,17,4,13,8,19,2,11,6,15,10]]
    if intervention=='signminus':dyn=-dyn
    forecast=center+dyn
    return (forecast,center,dyn,g) if detail else forecast

def openloop(net,x,span):
    with torch.no_grad():
        parts=[];h=x
        for t in range(0,span,20):
            h=net(h);parts.append(h)
        return torch.cat(parts,2)

def train(seed,names,prepared,truth):
    net=backbone.load('cylinder',seed);mem=prepared;x=mem.x;scale=unit(x)
    for name in names:
        kin,mode=MODES[name];k=gains().requires_grad_();opt=torch.optim.Adam([k],lr=.025)
        rng=np.random.default_rng(909);losses=[];start=time.monotonic()
        native=None
        if mode=='open':
            native=torch.cat([openloop(net,part,1200) for part in x.split(6)])
        for step in range(100):
            ids=rng.integers(len(x),size=6);h=x[ids];target=truth[ids];denom=scale[ids]
            span=1200 if step%5==4 else 200
            weights=np.ones(span//20)
            if span==200:weights[-2:]+=2.
            weights/=weights.sum()
            opt.zero_grad(set_to_none=True);loss=0.;total=0.
            for j,t in enumerate(range(0,span,20),1):
                b=native[ids,:,t:t+20] if native is not None else net(h)
                h=correct(b,mem.paths[kin][ids,:,t:t+20],mem.basis[ids],mem.unit[ids],mem.misfit[ids],
                          mem.spread[ids],mem.support[ids],k,t,mode)
                err=(h-b)-(target[:,:,t:t+20]-b)
                loss=loss+weights[j-1]*(err.square()/denom).mean()
                if j%10==0:
                    total+=float(loss.detach());loss.backward();h=h.detach();loss=0.
            torch.nn.utils.clip_grad_norm_([k],.3);opt.step()
            with torch.no_grad():k.clamp_(-1.5,1.5)
            if step==69:opt.param_groups[0]['lr']=.008
            if step==89:opt.param_groups[0]['lr']=.003
            losses.append(total)
        save(WEIGHTS/f'{name}_{seed}.json',dict(name=name,kind=kin,setting=mode,seed=seed,weights=k.detach().tolist()))
        save(OUT/f'train_{name}_{seed}.json',dict(loss=losses,seconds=time.monotonic()-start))
        print(name,seed,round(time.monotonic()-start,2),flush=True)

def main(seeds,names):
    configure();rows=dataset('fit');source=tensors()
    # Precompute lawful reference signals once in small batches. Only labels are loaded separately.
    batch=[]
    kinds=sorted({MODES[n][0] for n in names})
    for j in range(0,len(rows),6):
        part=rows[j:j+6];x=array(part,'x')
        batch.append(Plan(x,source,1200,[r['file'] for r in part],kinds))
    m=object.__new__(Plan)
    for key in ('x','basis','unit','misfit','spread','support'):
        setattr(m,key,torch.cat([getattr(v,key) for v in batch]))
    m.paths={kind:torch.cat([v.paths[kind] for v in batch]) for kind in kinds}
    del batch
    y=array(rows,'y')
    for seed in seeds:train(seed,names,m,y)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[42,7,109])
    p.add_argument('--names',nargs='+',choices=MODES,default=list(MODES));args=p.parse_args();main(args.seeds,args.names)
