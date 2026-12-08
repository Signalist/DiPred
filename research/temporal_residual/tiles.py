"""Localized complex residual decoder with history-conditioned temporal coefficients."""
import sys
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from reliability.backbone import configure
from .data import OUT, correction, panel, simple, write, read
from .screen import MODELS
from .spectral import coefficient


class Tiles:
    def __init__(self,size):
        self.ny,self.nx=size,2*size
        self.step=(self.ny//2,self.nx//2)
        self.size=(self.ny,self.nx)
        y,x=[torch.sin(torch.pi*(torch.arange(n,device="cuda")+.5)/n) for n in self.size]
        self.win=y[:,None]*x
        fy,fx=torch.meshgrid(torch.fft.fftfreq(self.ny,device="cuda"),
                             torch.fft.rfftfreq(self.nx,device="cuda"),indexing="ij")
        edge=(fx==0)|(fx==.5)
        special=edge&((fy==0)|(fy==-.5))
        self.keep=~edge|(fy>0)|special
        self.mul=1+(~special[self.keep]).double()
        radius=(fy.square()+fx.square()).sqrt()[self.keep]
        self.group=torch.bucketize(radius,radius.new_tensor([.08,.18,.33]))

    def patches(self,z):
        nc=z.shape[1]
        y,x=self.step
        a=F.pad(z.flatten(1,2),(x,x,y,y),mode="reflect")
        a=a.unfold(2,self.ny,y).unfold(3,self.nx,x)
        return a.permute(0,2,3,1,4,5).reshape(-1,nc,20,self.ny,self.nx)

    def fft(self,z):
        return torch.fft.rfft2(z.flatten(1,2)*self.win,norm="ortho")[:,:,self.keep].permute(2,0,1)

    def synthesis(self,pred,n):
        ntiles=pred.shape[1]
        spec=pred.new_zeros(ntiles,40,self.ny,self.nx//2+1)
        spec[:,:,self.keep]=pred.permute(1,2,0)
        for k in (0,self.nx//2):
            spec[:,:,self.ny//2+1:,k]=spec[:,:,1:self.ny//2,k].flip(2).conj()
        p=torch.fft.irfft2(spec,s=self.size,norm="ortho")*self.win
        y,x=self.step
        cols=p.view(n,-1,40*self.ny*self.nx).transpose(1,2)
        # Squared sine overlap on the cropped interior sums to one in both axes.
        out=F.fold(cols,(32+2*y,64+2*x),self.size,stride=self.step)
        return out[:,:,y:-y,x:-x].reshape(n,2,20,32,64)

    def features(self,h,b,d,mode,intervention=None):
        hp,bp,dp=map(self.patches,(h,b,d))
        anchor=hp[:,:,-1:]
        x=torch.cat([self.fft(hp[:,:,:-1]-anchor),self.fft(bp-anchor),self.fft(dp)],2)
        if mode=="fixed": return x
        q=self.fft(hp-hp.mean(2,keepdim=True)).reshape(-1,len(hp),2,20)
        e=q.abs().square().mean((2,3))
        amp=(torch.log1p(e/.0001)/3-1).clamp(-2,3)[:,:,None]
        speed=(hp[:,0].mean((1,2,3))/.15-1).clamp(-2,2)[None,:,None]
        gs=[speed,amp]
        if mode!="envelope":
            a,b=q[:,:,:,:-1],q[:,:,:,1:]
            den=(a.abs().square().mean((2,3))*b.abs().square().mean((2,3))).clamp_min(1e-24).sqrt()
            coh=((a.conj()*b).mean((2,3))/den)[:,:,None]
            if intervention=="reverse": coh=coh.conj()
            gs+=[coh.real,coh.imag]
        return torch.cat([x]+[x*g for g in gs],2)


class TileDecoder:
    def __init__(self,ck):
        self.tiles=Tiles(ck["size"])
        self.w=ck["w"].cuda()[self.tiles.group]
        self.mode=ck["mode"]

    def __call__(self,h,b,d,intervention=None):
        # Limit intermediate allocations for small tiles and many trajectories.
        out=[]
        for x,p,r in zip(h.split(4),b.split(4),d.split(4)):
            u=self.tiles.features(x,p,r,self.mode,intervention)
            out.append(self.tiles.synthesis(u@self.w,len(x)))
        return torch.cat(out)


@torch.no_grad()
def fit(kind,size,source,spec):
    geom=Tiles(size)
    h,b,y,_=source
    sums=[]
    for x,p,t in zip(h.split(8),b.split(8),y.split(8)):
        d=correction(spec,x,p)
        u=geom.features(x,p,d,kind)
        z=torch.cat([u,geom.fft(geom.patches(t-(p+d)))],dim=2)
        for j in range(4):
            mask=geom.group==j
            v=(z[mask].to(torch.complex128)*geom.mul[mask,None,None].sqrt()).flatten(0,1)
            if len(sums)<=j: sums.append(v.mH@v)
            else: sums[j].addmm_(v.mH,v)
    gram=torch.stack(sums)
    w=coefficient(gram[:,:-40,:-40],gram[:,:-40,-40:],None,.02,0,"predictable")
    return dict(size=size,mode=kind,w=w.cfloat().cpu())


@torch.no_grad()
def run(seed):
    from .conditional import measure
    source,val=panel("fit"),panel("calibration")
    spec=simple(seed);rows=[]
    if seed==42:
        z=torch.randn(2,2,20,32,64,device="cuda")
        for size in (8,16):
            geom=Tiles(size)
            torch.testing.assert_close(geom.synthesis(geom.fft(geom.patches(z)),len(z)),z,atol=2e-6,rtol=2e-6)
    sizes=[8,16] if seed==42 else [read(OUT/"tile-choice.json")["size"]]
    for size in sizes:
        for mode in ("fixed","envelope","phase"):
            ck=fit(mode,size,source,spec)
            name=f"tile{size}_{mode}"
            torch.save(ck,MODELS/f"{name}-{seed}.pt")
            net=TileDecoder(ck)
            for intervention in ([None,"reverse"] if mode=="phase" else [None]):
                mse=measure(net,val,spec,intervention)
                rows.append(dict(name=name,size=size,mode=mode,intervention=intervention or "none",mse=mse))
            pd.DataFrame(rows).to_csv(OUT/f"tiles-{seed}.csv",index=False)
            print(seed,name,rows[-1],flush=True)
    if seed==42:
        best=min((r for r in rows if r["intervention"]=="none"),key=lambda r:r["mse"])
        write(OUT/"tile-choice.json",best)


if __name__=="__main__":
    configure()
    for seed in map(int,sys.argv[1:]): run(seed)
