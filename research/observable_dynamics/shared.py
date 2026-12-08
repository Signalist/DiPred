"""One shared spectral operator conditioned on the measured/generated boundary and history energy."""
import sys
import time
import pandas as pd
import torch
from research.temporal_residual.data import correction
from research.temporal_residual.episode import training_fields
from research.temporal_residual.spectral import transform,partition,frequencies,coefficient
from research.temporal_residual.conditional import invert
from .common import Forecast, Native, OUT, WEIGHTS, panel


def features(arm,initial,h,s,tile,prior,generated):
    a=h[:,:,-1:]
    k=lambda x: transform(x)
    hist=k(h[:,:,:-1]-a)
    future=k(s-a)
    base=torch.cat([hist,future,k(tile-s)],-1)
    # The initial measured window supplies the common physical reference scale.
    def variance(x):
        return (x-x.mean(2,keepdim=True)).square().mean((1,2,3,4))
    energy=(variance(h)/(variance(initial)+1e-10)).clamp(0,4).sqrt()[None,:,None]
    pool=lambda x: x.unflatten(2,(5,4)).mean(3)
    summary=torch.cat([k(pool(h-a)),k(pool(s-a)),k(pool(tile-s))],-1)
    if arm=="spectral-plain": gated=k(torch.cat([h[:,:,3::4]-h[:,:,::4],s[:,:,3::4]-s[:,:,::4],tile[:,:,3::4]-tile[:,:,::4]],2))
    else: gated=summary*(1-energy)
    return torch.cat([base,summary*generated,gated,k(initial.mean(2,keepdim=True)-a),k(prior)],-1)


class Shared:
    def __init__(self,name,seed,native,w=None):
        self.name=name
        self.base=Forecast("tile16_phase",seed,native)
        self.g=partition("shell","cuda")
        self.w=(torch.load(WEIGHTS/f"{name}-{seed}.pt",map_location="cuda") if w is None else w)[self.g]

    def reset(self,h):
        self.initial=h
        self.prior=torch.zeros_like(h[:,:,:1])
        self.pending=None
        self.j=0

    def fields(self,h,b=None):
        if b is None: b=self.base.native(h.contiguous())
        d=correction(self.base.simple,h,b)
        s=b+d
        return b,s,s+self.base.head(h,b,d)

    def issue(self,h,task,b=None):
        if self.pending is not None or self.j>=9: raise RuntimeError("Issue/reveal sequence")
        b,s,p=self.fields(h,b)
        x=features(self.name,self.initial,h,s,p,self.prior,int(task=="unobserved" and self.j>0))
        out=p+invert(x@self.w,p)
        if task=="lttta": self.pending=p
        self.j+=1
        return out,b

    def reveal(self,y):
        if self.pending is None: raise RuntimeError("Missing forecast")
        self.prior=(y-self.pending).mean(2,keepdim=True)
        self.pending=None


class Stats:
    def __init__(self):
        self.g=partition("shell","cuda")
        self.mul=(1+(~frequencies("cuda")[3]).float()).sqrt()
        self.stats=[None]*4

    def add(self,x,e):
        z=torch.cat([x,transform(e)],-1)
        for k in range(4):
            ix=self.g==k
            v=(z[ix]*self.mul[ix,None,None]).flatten(0,1)
            gram=(v.mH@v).cdouble()
            self.stats[k]=gram if self.stats[k] is None else self.stats[k]+gram

    def solve(self):
        g=torch.stack(self.stats)
        return coefficient(g[:,:-40,:-40],g[:,:-40,-40:],None,.04,0,"predictable").cfloat()


@torch.inference_mode()
def fit(seed,data):
    # Shared sample indices across architecture and distribution controls.
    start=time.perf_counter()
    available=("spectral-shared","spectral-teacher","spectral-plain")
    net=Shared.__new__(Shared)
    net.base=Forecast("tile16_phase",seed,Native())
    h,b,y,_=panel("fit")
    ix=torch.arange(len(h))[torch.arange(len(h))%29%2==0]
    short={k:Stats() for k in ("spectral-shared","spectral-plain")}
    for ids in ix.split(8):
        z=h[ids]
        _,s,p=net.fields(z,b[ids])
        for arm,stat in short.items():
            stat.add(features(arm,z,z,s,p,torch.zeros_like(z[:,:,:1]),0),y[ids]-p)
    init_seconds=time.perf_counter()-start
    rows=[]
    for name in available:
        source=short["spectral-plain" if name=="spectral-plain" else "spectral-shared"]
        # Collection starts from the trained CL tile forecast. Short windows alone
        # cannot identify a response to generated histories with collapsed variance.
        w=torch.zeros_like(source.solve())
        for epoch in range(2):
            tic=time.perf_counter()
            g=Stats()
            g.stats=[v.clone() for v in source.stats]
            for batch in data.split(8):
                z=batch[:,:,:20].contiguous()
                for task in ("unobserved","lttta"):
                    h=z
                    prev=torch.zeros_like(h[:,:,:1])
                    for j in range(9):
                        _,s,p=net.fields(h)
                        x=features(name,z,h,s,p,prev,int(j>0 and task=="unobserved"))
                        pred=p+invert(x@w[g.g],p)
                        if not torch.isfinite(pred).all(): raise FloatingPointError((name,seed,epoch,j))
                        target=batch[:,:,20*(j+1):20*(j+2)]
                        g.add(x,target-p)
                        if task=="lttta": prev=(target-p).mean(2,keepdim=True)
                        h=target if task=="lttta" or name=="spectral-teacher" else pred
            w=g.solve()
            if not torch.isfinite(w).all(): raise FloatingPointError((name,epoch))
            torch.save(w.cpu(),WEIGHTS/f"{name}-{seed}.pt")
            rows.append(dict(method=name,round=epoch+1,seconds=time.perf_counter()-tic,init_seconds=init_seconds,
                             short_examples=len(ix),episode_examples=len(data)*18))
            pd.DataFrame(rows).to_csv(OUT/f"shared-fit-{seed}.csv",index=False)
            print(seed,name,epoch,rows[-1]["seconds"],flush=True)


if __name__=="__main__":
    data=training_fields().unflatten(0,(-1,5))[:,[1,3]].flatten(0,1)
    for seed in map(int,sys.argv[1:]): fit(seed,data)
