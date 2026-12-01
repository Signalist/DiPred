"""Paired observation interventions on already-used records. Every pair shares a release time."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from complement.data import records,storage
from .engines import ROOT,Suite
from .evaluate import moments,configure

ARMS=('mean','full','reference','handoff','small','anchor','harmonic','dmd','linear','open')
CLOCK=(1,2,4,8,16)

def geometry(z,variant):
    if variant=='reflect':
        return z.flip(-2)*z.new_tensor([1,-1])[None,:,None,None,None]
    if variant=='crop':
        a=z[...,32:];n,c,t,h,w=a.shape
        return F.interpolate(a.reshape(n,c*t,h,w),size=(h,64),mode='bilinear',align_corners=False).reshape(n,c,t,h,64)
    return z

def spectrum(z,dt):
    # Power summed over a fixed lattice of vector components; uses verification data for diagnosis only.
    x=z[:,:,::4,::4].transpose(0,1).flatten(1).double()
    x=(x-x.mean(0))*torch.hann_window(len(x),periodic=False,device=z.device,dtype=x.dtype)[:,None]
    power=torch.fft.rfft(x,dim=0).abs().square().sum(1);power[0]=0
    k=int(power.argmax());hz=k/(dt*len(x))
    return hz,float(power[max(1,k-1):k+2].sum()/power.sum().clamp_min(1.e-16))

def local_rate(x):
    z=x.transpose(1,2).flatten(2);z=z-z.mean(1,keepdim=True)
    w=torch.linspace(.015,np.pi-.015,256,device=x.device)
    t=w[:,None]*torch.arange(20,device=x.device)
    a=torch.stack((t.cos(),t.sin()),-1);a=a-a.mean(1,keepdim=True)
    mat=a @ torch.linalg.solve(a.transpose(1,2)@a+.02*torch.eye(2,device=x.device),a.transpose(1,2))
    power=(z@z.transpose(1,2)).flatten(1)@mat.flatten(1).T
    return float(w[power.argmax()]/(2*np.pi))

def run(tag):
    configure('cuda');suite=Suite('cuda',42);out=[];diagnostics=[]
    for r in records(tag):
        raw=torch.from_numpy(np.array(np.load(storage(r),mmap_mode='r'))).cuda()
        base_hz,concentration=spectrum(raw,.005)
        for origin in (400,700):
            settings=[('cadence',s,20) for s in CLOCK]+[(v,1,20) for v in ('reflect','crop','remove_source')]
            settings += [('short_prefix',1,n) for n in (2,5,10)]
            for variant,stride,nobs in settings:
                H=max(200,20*int(np.ceil(800/(20*stride))))
                x=raw[:,origin-19*stride:origin+1:stride][None].contiguous()
                y=raw[:,origin+stride:origin+(H+1)*stride:stride][None].contiguous()
                x,y=geometry(x,variant),geometry(y,variant)
                if nobs<20:x=torch.cat((x[:,:,-nobs:-nobs+1].expand(-1,-1,20-nobs,-1,-1),x[:,:,-nobs:]),2)
                excl=None
                if variant=='remove_source':
                    lib=suite.analog.lib
                    idx=(x.square().mean().sqrt().log()-lib['scale'].log()).abs().argmin()
                    excl=[lib['files'][int(idx)]]
                if variant=='cadence':
                    diagnostics.append(dict(cohort=tag,file=r['file'],condition=r['re'],origin=origin,stride=stride,
                        prefix_cycles_offline=19*stride*.005*base_hz,truth_hz_offline=base_hz,power_fraction=concentration,
                        estimated_hz_prefix=local_rate(x)/(stride*.005)))
                spans={'frame20':np.arange(1,21),'frame200':np.arange(1,201),'tail200':np.arange(161,201),
                       'common_0.8s':np.arange(16,161,16)//stride,'common_4s':np.arange(16,801,16)//stride,
                       'common_last_0.8s':np.arange(656,801,16)//stride}
                for arm in ARMS:
                    if variant=='remove_source' and arm not in ('reference','anchor','handoff','linear'):continue
                    v,c=suite.run(arm,x,H,exclude=excl)
                    for span,idx in spans.items():
                        at=torch.tensor(idx-1,device=x.device)
                        mse,truth,change,cross,dc,dcc=moments(x,y.index_select(2,at),v.index_select(2,at))[0]
                        out.append(dict(cohort=tag,file=r['file'],condition=r['re'],origin=origin,
                            intervention=variant,stride=stride,prefix_count=nobs,span=span,arm=arm,mse=mse,
                            truth=truth,change=change,cross=cross,change_dc=dc,cross_dc=dcc,
                            last_seconds=.005*stride*idx[-1],scored_instants=len(idx),horizon=H,calls=c))
        print(tag,r['file'],flush=True)
    pd.DataFrame(out).to_csv(ROOT/'results'/f'interventions_{tag}.csv.gz',index=False)
    pd.DataFrame(diagnostics).to_csv(ROOT/'results'/f'frequency_{tag}.csv',index=False)
if __name__=='__main__':
    import sys
    run(sys.argv[1])
