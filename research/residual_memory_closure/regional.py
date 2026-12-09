"""Region-conditioned full-window temporal maps with data-trained gain."""
import torch
from torch import nn
import torch.nn.functional as F
from .model import observed

def cells(x):
    n,c,h,w=x.shape
    return x.reshape(n,c,4,8,4,16).permute(2,4,0,3,5,1).reshape(16,-1,c)

def uncell(v,n):
    return v.reshape(4,4,n,8,16,-1).permute(2,5,0,3,1,4).reshape(n,-1,32,64)

class Regional(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind;self.pooled=kind=="RPOOL"
        haar=torch.tensor([[.5,.5,.5,.5],[.5,.5,-.5,-.5],[.70710678,-.70710678,0,0],[0,0,.70710678,-.70710678]])
        self.register_buffer("haar",haar)
        self.register_buffer("w",torch.zeros(16,200,40))
        self.linear=kind in ("RLOW","RSHRINK")
        if self.linear:return
        self.gain=nn.Sequential(nn.Conv2d(6,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,40,1))
        nn.init.normal_(self.gain[-1].weight,std=.01);nn.init.zeros_(self.gain[-1].bias)

    def features(self,h,b,p):
        h,b,p=(observed(v,self.pooled) for v in (h,b,p))
        mu=h.mean(2,keepdim=True)
        signals=torch.cat([h-mu,p-mu,b-p],1)/.02
        ordered=torch.einsum("nctkyx,lk->nctlyx",signals.unflatten(2,(5,4)),self.haar)
        coarse=ordered[:,:4,:5,0].flatten(1,2)
        neigh=F.pad(coarse,(1,1,1,1),mode="replicate")
        diffs=[v-coarse for v in (neigh[:,:,:-2,1:-1],neigh[:,:,2:,1:-1],neigh[:,:,1:-1,:-2],neigh[:,:,1:-1,2:])]
        x=cells(torch.cat([ordered.flatten(1,3),*diffs],1))
        context=torch.cat([mu.squeeze(2)/.15,torch.log1p(signals[:,:2].square().mean(2)),
                           torch.log1p(signals[:,2:4].square().mean(2))],1)
        return x,context

    def components(self,h,b,p):
        x,c=self.features(h,b,p)
        return .02*uncell(x@self.w,len(h)),c

    def correct(self,h,b,p,state=None,anchor=None,initial_scale=None,mode="normal"):
        d,c=self.components(h,b,p)
        if self.linear:return p+d.unflatten(1,(2,20)),None,None,None,dict(increment=d.square().mean().sqrt())
        g=torch.ones_like(d) if mode=="unit-gain" else 2*self.gain(c).sigmoid()
        return p+(g*d).unflatten(1,(2,20)),None,None,None,dict(gate=g.mean(),increment=(g*d).square().mean().sqrt())

    def reveal(self,z,issued,truth,scale,mode):return None
