"""Two-mode nearest-source oscillator, fitted once, initialized by the observed prefix."""
import sys
import numpy as np
import torch
from reliability.backbone import configure
from conditional_rollout.memory import flatten,unflatten
from .data import records,storage,WEIGHTS

def fit(domain):
    library=torch.load(WEIGHTS/f'analog_{domain}.pt')
    items=[]
    for i,r in enumerate(records(domain+'_fit')):
        unit=library['scale'][i].cuda();basis=library['planes'][i].cuda()
        arr=np.load(storage(r),mmap_mode='r')
        y=flatten(torch.from_numpy(arr.copy()).cuda()[None])[0]/unit
        mu=y.mean(0)
        z=(y-mu)@basis
        sd=z.std(0).clamp_min(1.e-6);z=z/sd
        phi=torch.atan2(z[:,1],z[:,0])
        d=phi[1:]-phi[:-1];omega=torch.atan2(d.sin(),d.cos()).mean()
        items.append(dict(unit=unit,mu=mu,basis=basis,sd=sd,omega=omega))
    torch.save({k:torch.stack([r[k] for r in items]).cpu() for k in items[0]},WEIGHTS/f'oscillator_{domain}.pt')

class Oscillator:
    def __init__(self,domain):
        self.cfg=torch.load(WEIGHTS/f'oscillator_{domain}.pt',map_location='cuda')
    def __call__(self,x,H):
        c=self.cfg;u=flatten(x).square().mean((1,2)).sqrt().clamp_min(1.e-8)
        ds=(u[:,None].log()-c['unit'][None].log()).abs()
        _,idx=ds.min(1);m=c['mu'][idx];b=c['basis'][idx];sd=c['sd'][idx];w=c['omega'][idx]
        z=((flatten(x)/u[:,None,None]-m[:,None])@b)/sd[:,None]
        def rotate(z,a):
            v=torch.stack((-z[...,1],z[...,0]),-1)
            return z*a.cos()[:,:,None]+v*a.sin()[:,:,None]
        observed=-torch.arange(-19,1,device=x.device)[None]*w[:,None]
        initial=rotate(z,observed).mean(1,keepdim=True)
        advance=torch.arange(1,H+1,device=x.device)[None]*w[:,None]
        future=rotate(initial,advance)*sd[:,None]
        return unflatten((m[:,None]+future@b.transpose(1,2))*u[:,None,None])
if __name__=='__main__':
    configure()
    for domain in sys.argv[1:]:fit(domain)
