"""Non-neural physical seven-forecast aggregation on the same frozen reverse features."""
import json
import sys
from pathlib import Path
import torch
from torch import nn
HERE=Path(__file__).resolve().parent;REV=HERE.parent/'reverse_observer'
for p in (REV,HERE.parent,HERE.parent.parent):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from observer_field import prepared,tile,untile
from issued import LABELS,Library
from train_repair import load_reverse

def design(f):
    pooled=f.mean((1,2,3),keepdim=True).expand_as(f)
    return torch.cat([f,pooled],-1)

def dirs(z):
    base=z[:,:,0]
    return torch.stack([tile(z[:,:,k]-base) for k in range(1,7)],-2)

def transform(f,mu,sd):
    return ((design(f)-mu)/sd).clamp(-8,8)

class ReverseMix:
    def __init__(self,track='expanded',method='ridge'):
        self.method=method
        self.pack=torch.load(HERE/f'{track}_{method}.pt',map_location='cuda');self.reverse=None;self.lib=None;self.track=track

    def coeff(self,f):
        if self.method=='global':return self.pack['weights'][1:].expand(*f.shape[:-1],6)
        phi=transform(f,self.pack['mu'],self.pack['sd'])
        y=phi@self.pack['beta']+self.pack['bias']
        if self.method=='ridge':return y.clamp(-2,2)
        return y.softmax(-1)[...,1:]

    @torch.no_grad()
    def from_fields(self,x,fields):
        z=torch.stack([fields[k] for k in LABELS],2) if isinstance(fields,dict) else fields
        if self.method=='global':
            return (z*self.pack['weights'].view(1,1,7,1,1,1)).sum(2)
        if self.reverse is None:self.reverse=load_reverse(self.track)
        f,_,base=prepared(x,z,self.reverse,'signed')
        d=dirs(z);w=self.coeff(f)
        return base+untile((w[...,None]*d).sum(-2))

    def __call__(self,x,b,v):
        if self.lib is None:self.lib=Library()
        return self.from_fields(x,self.lib(x,b,v))
