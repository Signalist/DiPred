"""Minimal inference path for the same source-selected handoff and compact POD residual forecasts."""
import argparse
import json
import time
import numpy as np
import torch
from conditional_rollout.adapt import Plan,correct
from conditional_rollout.source import tensors
from conditional_rollout.memory import flatten
from conditional_rollout.data import WEIGHTS as OLD
from conditional_rollout.policy import stage
from long_piv import backbone
from reliability.backbone import configure
from .data import WEIGHTS,OUT,SEEDS,cases,read,save
from .references import Reference,Native
from .policy import old_weights,legacy_weight,expand
from .rollout import transition
from . import preview
from .oscillator import Oscillator
PHASE=('planes.pt','harmonics.pt','rate.json','clock.json','prefix_response.json','damping.json')

def pack(domain,seed):
    lib=torch.load(WEIGHTS/f'analog_{domain}.pt',map_location='cpu')
    torch.save(lib['basis'][:,:preview.WIDTH].contiguous().clone(),WEIGHTS/f'pod_{domain}.pt')
    for name,kind in [('closed',domain),('open',domain+'_open')]:
        path=WEIGHTS/f'preview_{kind}_{seed}.npz'
        with np.load(path) as f:
            for mode in ('ordered','unordered','observed'):
                pref='compact_'+mode+'_'
                d={k[len(pref):]:torch.from_numpy(f[k].copy()) for k in f.files if k.startswith(pref)}
                if not d:raise ValueError(str(path))
                torch.save(d,WEIGHTS/f'release_{domain}_{seed}_{name}_{mode}.pt')

class Forecast:
    def __init__(self,domain,seed,arm):
        self.domain=domain;self.seed=seed;self.arm=arm;self.paths=[]
        self.schedule=(0,0)
        if arm=='oscillator':
            self.clk=Oscillator(domain)
            self.paths.append(WEIGHTS/f'oscillator_{domain}.pt')
        if arm not in ('oscillator','native','initialmean'):
            if domain=='station':
                self.src=tensors()
                self.paths.extend(OLD/k for k in PHASE)
            else:
                self.ref=Reference(domain)
                self.paths.append(WEIGHTS/f'analog_{domain}.pt')
        if arm not in ('reference','oscillator','initialmean'):
            self.native=Native(domain,seed)
            self.paths.append(backbone.path('cylinder',seed) if domain=='station' else WEIGHTS/f'fno_forced_{seed}.pt')
        if arm in ('hard','smooth','smoothopen','widehard','widesmooth') or arm.startswith(('pod_compact_','opod_compact_')):
            p=WEIGHTS/(f'wide_{domain}.json' if arm.startswith('wide') else f'{domain}_handoff.json');self.paths.append(p)
            self.schedule=json.loads(p.read_text())['hard' if arm in ('hard','widehard') else 'smooth']
        self.memory=arm.startswith(('pod_compact_','opod_compact_'))
        if self.memory:
            path=WEIGHTS/f'pod_{domain}.pt';self.U=torch.load(path,map_location='cuda')
            self.mode=arm.split('_')[-1];self.paths.append(path)
            typ='open' if arm.startswith('opod') else 'closed'
            path=WEIGHTS/f'release_{domain}_{seed}_{typ}_{self.mode}.pt'
            self.model={'compact_'+self.mode+'_'+k:v for k,v in torch.load(path,map_location='cuda').items()}
            self.paths.append(path)
        if arm in ('legacy','oldopen'):
            path=OLD/f'{"adaptblend" if arm=="legacy" else "openfit"}_{seed}.json'
            self.k=torch.tensor(json.loads(path.read_text())['weights'],device='cuda')
            self.paths.append(path)

    @torch.inference_mode()
    def __call__(self,x,H=1200):
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or H%20 or not 0<H<=1200:raise ValueError('unexpected prefix or horizon')
        if self.arm=='oscillator':return self.clk(x,H)
        if self.arm=='initialmean':return x.mean(2,keepdim=True).expand(-1,-1,H,-1,-1)
        if self.arm!='native':
            if self.domain=='station':
                p=Plan(x,self.src,H);r=p.paths['ordered']
                ctx=dict(unit=p.unit,misfit=p.misfit,spread=p.spread,support=p.support,basis=p.basis,R=r)
                # Compact readouts discard all five diagnostics that would require the separate analogue library.
                ctx['dist']=ctx['rate']=torch.zeros_like(p.unit)
            else:
                ctx=self.ref.build(x,H);r=ctx['R']
            if self.arm=='reference':return r
        h=x;sc=self.native.scale(x);releases=[];innovations=[]
        for j in range(H//20):
            t=20*j
            if self.arm=='native':
                h=self.native(h,sc);releases.append(h);continue
            rr=r[:,:,t:t+20]
            if self.arm in ('legacy','oldopen'):
                b=self.native(h,sc)
                if self.arm=='oldopen':
                    v=correct(b,rr,ctx['basis'],ctx['unit'],ctx['misfit'],ctx['spread'],ctx['support'],self.k,t,'open')
                else:
                    g=legacy_weight(ctx,b,rr,t,self.k[:,0]) if self.domain=='station' else torch.full_like(ctx['unit'],min(.85,(j+.5)/8))
                    v=b+expand(g)*(rr-b)
                h=b if self.arm=='oldopen' else v
            else:
                g=transition(j,self.schedule)
                if g<1:
                    b=self.native(h,sc)
                    if self.memory:innovations.append(preview.projected(b-rr,ctx,self.U))
                    v=b+g*(rr-b)
                    h=b if self.arm=='smoothopen' or self.arm.startswith('opod') else v
                    if self.memory and j+1==sum(self.schedule):
                        feat=preview.features(x,ctx,self.U,innovations)[self.mode]
                        feat=torch.cat([ctx['unit'].log()[:,None],feat[:,5:]],1)
                elif self.memory:v=rr+preview.deploy(feat,self.model,'compact_'+self.mode,j,self.U,ctx)
                else:v=rr
            releases.append(v)
        return torch.cat(releases,2)

def bench(domain):
    modes=('initialmean','native','reference','oscillator','hard','smooth','widehard','widesmooth','smoothopen','oldopen','legacy','pod_compact_ordered','opod_compact_ordered')
    rows=cases(domain+'_dev')[:4];results=[]
    for mode in modes:
        torch.cuda.synchronize();start=time.perf_counter()
        net=Forecast(domain,42,mode);torch.cuda.synchronize();loaded=time.perf_counter()-start
        for n in (1,4):
            x=read(rows[:n],0,20)
            for H in (200,1200):
                net(x,H);times=[]
                for _ in range(5):
                    torch.cuda.synchronize();t=time.perf_counter();v=net(x,H);torch.cuda.synchronize();times.append(time.perf_counter()-t)
                results.append(dict(arm=mode,batch=n,H=H,load_s=loaded,seconds=times,bytes=sum(p.stat().st_size for p in set(net.paths)),
                                    assets=[p.name for p in net.paths],finite=bool(v.isfinite().all())))
    save(OUT/f'cost_{domain}.json',dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,rows=results))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['pack','bench','forecast']);p.add_argument('domain',choices=['station','forced'])
    p.add_argument('--input');p.add_argument('--output');p.add_argument('--arm',default='pod_compact_ordered');p.add_argument('--seed',type=int,default=42);p.add_argument('--horizon',type=int,default=1200)
    a=p.parse_args();configure()
    if a.task=='pack':
        for s in SEEDS:pack(a.domain,s)
    elif a.task=='bench':bench(a.domain)
    else:
        x=torch.from_numpy(np.load(a.input)).float().cuda()
        f=Forecast(a.domain,a.seed,a.arm)
        np.save(a.output,f(x,a.horizon).cpu().numpy())
