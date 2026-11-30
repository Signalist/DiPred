"""Estimate source wake planes, then initialize a clock using just the 20 observed frames."""
import json
import math
import numpy as np
import torch
from .data import WEIGHTS,OUT,array,dataset,save

def flatten(v):
    return v.transpose(1,2).reshape(len(v),v.shape[2],-1)

def unflatten(v):
    return v.reshape(len(v),v.shape[1],2,32,64).transpose(1,2)

def phases(z):
    return torch.atan2(z[...,1],z[...,0])

def wrapped(a):
    return torch.atan2(a.sin(),a.cos())

def fit_bank():
    rows=dataset('fit'); records=sorted({r['file'] for r in rows})
    bank=[];stats=[]
    torch.manual_seed(733)
    for n in records:
        part=[r for r in rows if r['file']==n]
        values=flatten(torch.cat([array(part,'x'),array(part,'y')],2))
        speed=values.square().mean().sqrt()
        a=values/speed
        mean=a.mean((0,1));centered=a-mean
        mat=centered.flatten(0,1)
        # A small oversampled range gives the first two physical POD modes.
        _,_,v=torch.pca_lowrank(mat,q=8,center=False,niter=3)
        basis=v[:,:2].contiguous(); coeff=centered@basis
        sig=coeff.square().mean((0,1)).sqrt().clamp_min(1e-6)
        z=coeff/sig; phi=phases(z)
        direction=wrapped(phi[:,5:]-phi[:,:-5]).mean().sign()
        basis[:,1]*=direction
        z=z*torch.stack([torch.ones_like(direction),direction])
        phi=phases(z); increment=wrapped(phi[:,1:]-phi[:,:-1])
        rates=increment.mean(1)
        omega=rates.mean()
        fraction=coeff.square().sum() / centered.square().sum().clamp_min(1e-10)
        stats.append(dict(file=n,omega=float(omega),segment_omega=rates.tolist(),period=float(2*math.pi/omega),
                          energy_fraction=float(fraction),unit=float(speed)))
        bank.append(dict(mean=mean,basis=basis,sig=sig,omega=omega,speed=speed))
    tensors={k:torch.stack([entry[k] for entry in bank]).cpu() for k in bank[0]}
    torch.save(dict(files=records,**tensors),WEIGHTS/'planes.pt')
    save(OUT/'planes_fit.json',stats)

class WakeMemory:
    def __init__(self,x,bank,exclude=None,frequency_mix=.25):
        self.x=x; self.mix=frequency_mix
        self.speed=flatten(x).square().mean((1,2)).sqrt().clamp_min(1e-8)
        signal=flatten(x)/self.speed[:,None,None]
        distance=(self.speed[:,None].log()-bank['speed'][None].log()).abs()
        if exclude:
            for i,name in enumerate(exclude):
                if name in bank['files']:
                    distance[i,bank['files'].index(name)]=float('inf')
        idx=distance.topk(3,largest=False).indices
        d=distance.gather(1,idx)
        self.w=torch.softmax(-d/.035,dim=1)
        self.mean=bank['mean'][idx];self.basis=bank['basis'][idx];self.sig=bank['sig'][idx]
        self.omega=bank['omega'][idx]
        z=self.project(signal)
        phi=phases(z)
        delta=wrapped(phi[:,:,1:]-phi[:,:,:-1])
        # Slope of a least-squares straight line through the unwrapped prefix phases.
        seq=torch.cat([phi[:,:,:1],phi[:,:,:1]+delta.cumsum(2)],2)
        v=torch.arange(20,device=x.device)-9.5
        obs_rate=(seq*v).sum(2)/v.square().sum()
        self.rate=(1-frequency_mix)*self.omega+frequency_mix*torch.minimum(torch.maximum(obs_rate,.45*self.omega),1.65*self.omega)
        self.end=(seq-self.rate[:,:,None]*v).mean(2)+9.5*self.rate
        radius=z.norm(dim=-1)
        self.radius=radius.mean(2).clamp(.35,2.5)
        approx=self.mean[:,:,None]+(z*self.sig[:,:,None])@self.basis.transpose(-1,-2)
        self.misfit=((signal[:,None]-approx).square().mean((2,3))*self.w).sum(1).sqrt()
        self.distance=(d*self.w).sum(1)
        self.slope_ratio=((obs_rate/self.omega)*self.w).sum(1)
        self.ref=unflatten((self.mean*self.w[:,:,None]).sum(1)[:,None]*self.speed[:,None,None])
        self.order=np.arange(20)
    def project(self,signal):
        return ((signal[:,None]-self.mean[:,:,None])@self.basis)/self.sig[:,:,None]
    def combine(self,q):
        v=(q*self.sig[:,:,None])@self.basis.transpose(-1,-2)
        return unflatten((v*self.w[:,:,None,None]).sum(1)*self.speed[:,None,None])
    def clock(self,t,length=20):
        lead=torch.arange(1,length+1,device=self.x.device)
        ang=self.end[:,:,None]+self.rate[:,:,None]*(t+lead)
        return torch.stack([ang.cos(),ang.sin()],-1)
    def fields(self,b,t,variant='ordered',history=None):
        z=self.project(flatten(b)/self.speed[:,None,None])
        r=z.norm(dim=-1,keepdim=True);unit=z/r.clamp_min(.08)
        axis=self.clock(t)
        if variant=='reverse':
            axis=self.clock(t).flip(2)
        elif variant=='shuffle':
            axis=axis[:,:,[7,14,1,18,5,12,3,16,9,0,17,4,13,8,19,2,11,6,15,10]]
        elif variant=='reset' and t>0:
            zh=self.project(flatten(history)/self.speed[:,None,None])
            angle=phases(zh[:,:,-1:])+self.rate[:,:,None]*torch.arange(1,21,device=b.device)
            axis=torch.stack([angle.cos(),angle.sin()],-1)
        elif variant=='backward':
            angle=self.end[:,:,None]-self.rate[:,:,None]*(t+torch.arange(1,21,device=b.device))
            axis=torch.stack([angle.cos(),angle.sin()],-1)
        wave=self.combine(z)
        bg=self.ref-b.mean(2,keepdim=True)+wave.mean(2,keepdim=True)
        fluct=b-b.mean(2,keepdim=True)
        amplitude=self.combine((self.radius[:,:,None,None]-r)*unit)
        dynamic=self.combine(r*(axis-unit))
        # If the modal component has completely collapsed, an angle-only turn has no leverage.
        if variant=='shared':
            dynamic=dynamic.mean(2,keepdim=True).expand_as(b)
        if variant=='radial':
            dynamic=self.combine((self.radius[:,:,None,None]-r)*unit)
        if variant=='unordered':
            dynamic=self.combine(r*(axis.mean(2,keepdim=True)-unit))
        return bg,fluct,amplitude,dynamic
    def standalone(self,t):
        return self.ref+self.combine(self.radius[:,:,None,None]*self.clock(t))

def load_bank():
    return torch.load(WEIGHTS/'planes.pt',map_location='cuda')

if __name__=='__main__':
    fit_bank()
