"""Batch the same displacement correlations and verify the frozen Motion head."""
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F
from .data import OUT,atomic_json,dev,read_json,subject
from .evaluation import load
from .motion import pattern_velocity,pool,transported
from .screen import input_fields
from types import SimpleNamespace


def vector_velocity(x):
    n,_,_,h,w=x.shape
    a,b=x[:,:,:-2],x[:,:,2:]
    a=(a-a.mean(2,keepdim=True)).flatten(1,2)
    b=(b-b.mean(2,keepdim=True)).flatten(1,2)
    yy=torch.arange(h,device=x.device)
    xx=torch.arange(w,device=x.device)
    dys=torch.arange(-4,5,device=x.device)
    dxs=torch.arange(-6,7,device=x.device)
    # Compare all horizontal source/destination pairs in each of nine source
    # rows, then keep the thirteen local offsets. The Gram matrices share b.
    sources=yy[:,None]-dys
    arows=a.permute(0,2,1,3)[:,sources.clamp(0,h-1)].permute(0,1,3,2,4).reshape(n,h,a.shape[1],9*w)
    all_products=(b.permute(0,2,3,1)@arows)/a.shape[1]
    xs=xx[:,None]-dxs
    cols=(torch.arange(9,device=x.device)[:,None,None]*w+xs.clamp(0,w-1)[None]).permute(1,0,2).reshape(w,117)
    support=((sources>=0)&(sources<h))[:,None,:,None]&((xs>=0)&(xs<w))[None,:,None,:]
    valid=support.reshape(h,w,117).permute(2,0,1)[None].to(x.dtype)
    dot=all_products.gather(-1,cols.expand(n,h,-1,-1)).permute(0,3,1,2)*valid
    ea=a.square().mean(1,keepdim=True)
    shifted=F.unfold(ea,(9,13),padding=(4,6)).reshape(n,117,h,w).flip(1)
    eb=b.square().mean(1,keepdim=True)
    rho=pool(dot,9)/(pool(shifted,9)*pool(eb*valid,9)).clamp_min(1e-18).sqrt()
    penalty=.002*(dys[:,None]**2+dxs[None,:]**2).flatten()[None,:,None,None]
    scores=torch.where(pool(valid,9)>=.65,rho-penalty,-3.)
    peak=scores.argmax(1,keepdim=True)
    iy,ix=peak//13,peak%13
    center=scores.gather(1,peak)
    def delta(i,stride,limit):
        lo=scores.gather(1,(peak-stride).clamp(0,116))
        hi=scores.gather(1,(peak+stride).clamp(0,116))
        return (.5*(lo-hi)/(lo-2*center+hi).clamp_max(-1e-6)).clamp(-.5,.5)*((i>0)&(i<limit))
    return torch.cat((ix-6+delta(ix,1,12),iy-4+delta(iy,13,8)),1)*(.5*(center>.1))


@torch.inference_mode()
def run():
    s=subject()
    _,d=dev(s)
    rec=read_json(OUT/'fit_Motion.json')['rows'][-1]
    net=load('Motion',rec,d.p.device)
    def prediction(x,p,h,method):
        v=method(x)
        feat=transported(x,v)-p
        z=input_fields(SimpleNamespace(x=x,p=p),s,'Motion',(feat,torch.zeros_like(feat)),h)
        return v,net(z)*s.scale
    worst_flow=worst_field=worst_risk=0.
    for ix in torch.arange(len(d.cases)).split(4):
        x,p,h=d.x[ix],d.p[ix],d.x[ix].double()-d.previous_p[ix].double()
        a,r=prediction(x,p,h,pattern_velocity)
        b,v=prediction(x,p,h,vector_velocity)
        diff=lambda z:float(z.abs().max())
        worst_flow=max(worst_flow,diff(a-b));worst_field=max(worst_field,diff(r-v))
        y=d.y[ix].double()-p.double()
        loss=lambda z:(z.double()-y).square().mean((1,2,3,4))
        worst_risk=max(worst_risk,diff(loss(r)-loss(v)))
    t={'original':[],'vector':[]}
    for round_ in range(25):
        ids=round_%len(d.cases)
        x,p,h=(v[ids:ids+1] for v in (d.x,d.p,d.previous_p))
        h=x.double()-h.double()
        ordered=[('original',pattern_velocity),('vector',vector_velocity)]
        for name,fn in (ordered if round_%2==0 else ordered[::-1]):
            torch.cuda.synchronize()
            tick=perf_counter()
            prediction(x,p,h,fn)
            torch.cuda.synchronize()
            if round_>=4:
                t[name].append(1000*(perf_counter()-tick))
    times={k:median(v) for k,v in t.items()}
    out=dict(windows=len(d.cases),velocity_max=worst_flow,field_max=worst_field,risk_max=worst_risk,
             ms=times,speedup=times['original']/times['vector'],batch=1,repeats=21,
             parity_passed=worst_risk<1e-8 and worst_field<1e-4)
    atomic_json(OUT/'vectorized_motion.json',out)
    print('VECTORIZED',out,flush=True)

if __name__=='__main__':
    run()
