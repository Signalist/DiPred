"""Inspect one source-selected head. Only the measured prefix is accepted."""
import argparse
import time
import numpy as np
import pandas as pd
import torch
from experiment import ROOT,init
from readouts import models,apply
from design import delay
from state_data import Native,acquire,pack,unpack,UNIT
from fit_state import load_split

class Forecaster:
    def __init__(self,kind,fold,seed,arm,native):
        if kind not in ('cross','prefix','whole') or arm not in ('A','fir_prev','k1_prev','k1_same'):
            raise ValueError((kind,arm))
        if kind=='whole' and arm not in ('k1_prev','fir_prev'):
            raise ValueError(arm)
        self.full=kind=='whole'
        self.native=native
        self.base,self.common=init()
        pref=kind=='prefix'
        self.stats=torch.load(ROOT/(('prefix_' if pref else '')+f'fold{fold}')/'stats.pt')
        self.arm=arm
        self.net=None if arm=='A' else models(fold,seed,pref)[arm.split('_')[0]]
        path=ROOT/'whole'/f'heads_{fold}_{seed}.pt' if self.full else ROOT/'scores'/f'{kind}_{fold}_{seed}'/'heads.pt'
        self.w=torch.load(path,map_location='cuda')[arm]

    @torch.inference_mode()
    def head(self,raw,b):
        x=(raw-self.common['mean'])/self.common['scale']
        d,_,a=self.base(x)
        v=b+UNIT*unpack(d)
        lead=torch.linspace(0,1,20,device=x.device)[None,:,None,None,None].expand_as(a[...,:1])
        extra=torch.zeros_like(a)
        if self.net is not None:
            _,z,_=self.net((raw-self.stats['mean'])/self.stats['scale'])
            extra=z if self.arm.endswith('same') else delay(z,1)
        features=torch.cat((torch.ones_like(lead),lead,lead.square(),x.square().mean(-1,keepdim=True).sqrt(),pack(v),a,extra),-1)
        return v+UNIT*unpack(features@self.w) if self.full else apply(v,features[:,1:],self.w)

    @torch.inference_mode()
    def __call__(self,prefix):
        b,raw,_,calls=acquire(self.native,prefix)
        assert calls==4*len(prefix)
        return self.head(raw,b)

def audit():
    cache=load_split('source_selection')
    native=Native()
    x=cache['x'][:4].cuda()
    out=[]
    for kind in ['cross','prefix','whole']:
        for arm in (['fir_prev','k1_prev'] if kind=='whole' else ['A','fir_prev','k1_prev','k1_same']):
            m=Forecaster(kind,0,42,arm,native)
            live=m(x)
            expected=m.head(cache['f'][:4].cuda(),cache['b'][:4].cuda())
            torch.testing.assert_close(live,expected,atol=2e-7,rtol=0.)
            dataset=pd.read_csv(ROOT/'whole/windows.csv.gz').query('fold==0 and seed==42') if kind=='whole' else pd.read_csv(ROOT/'scores'/f'{kind}_0_42'/'windows.csv.gz')
            window=dataset.query("split=='source_selection' and arm==@arm").iloc[:4]
            mse=(live-cache['y'][:4].cuda()).square().mean((1,2,3,4)).cpu().numpy()
            assert np.allclose(mse,window.mse,rtol=2e-5,atol=1.e-11)
            xx=x[:1].contiguous()
            samples=[]
            for i in range(26):
                torch.cuda.synchronize()
                begin=time.perf_counter()
                m(xx)
                torch.cuda.synchronize()
                if i>=5:samples.append((time.perf_counter()-begin)*1000)
            out.append(dict(kind=kind,arm=arm,batch1_median_ms=np.median(samples),p90=np.percentile(samples,90),
                backbone_parameters=sum(p.numel() for p in native.net.parameters()),direct_parameters=sum(p.numel() for p in m.base.parameters()),
                state_parameters=0 if m.net is None else sum(p.numel() for p in m.net.parameters()),readout_parameters=m.w.numel(),
                live_cached_max=(live-expected).abs().max().item(),denoises=4))
    pd.DataFrame(out).to_csv(ROOT/'cost.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--audit',action='store_true')
    p.add_argument('--kind',choices=['cross','prefix','whole'],default='cross')
    p.add_argument('--arm',choices=['A','fir_prev','k1_prev','k1_same'],default='k1_prev')
    p.add_argument('--fold',type=int,default=0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--input')
    p.add_argument('--output')
    a=p.parse_args()
    if a.audit:audit()
    else:
        x=np.load(a.input,allow_pickle=False)
        if x.shape!=(2,20,32,64):raise ValueError(x.shape)
        model=Forecaster(a.kind,a.fold,a.seed,a.arm,Native())
        value=model(torch.as_tensor(x,device='cuda',dtype=torch.float32)[None])[0]
        np.save(a.output,value.cpu().numpy())
