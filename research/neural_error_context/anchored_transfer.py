"""Neural conditional assimilation into a frozen strong history using signed local error directions."""
import torch
from torch import nn
from dataset_v5 import ROOT,Reference
from transport_stencil import blocks,field,design,derivative
from spectral_state import prior_fields
from spectral_history import SpectralHistory

def representation(x,q,h,e,s):
    # No-q refits receive E in the reference slot and still have independently learnable directions.
    f,_=design(x,q,h,s)
    d=q-s
    ds=[d,e-s,h-s]
    for a in (d,s-x[:,:,-1:],e-h):
        ds.extend([derivative(a,-1),derivative(a,-2)])
    # A long-lead reference can improve an earlier/later forecast through its trajectory tangent.
    ds.extend([d-torch.cat([d[:,:,:1],d[:,:,:-1]],2),
               d-torch.cat([d[:,:,:1].expand(-1,-1,4,-1,-1),d[:,:,:-4]],2)])
    p=torch.stack([blocks(v) for v in ds],-2)
    # All update amplitudes have a measured unit: a lead-specific RMS error from cheap predictors inside X.
    var=f[...,0].exp()
    scale=((f[...,13].exp()+f[...,18].exp()+f[...,23].exp())*var/3).clamp_min(1e-11).sqrt()
    norm=p.square().mean(-1).clamp_min(1e-12).sqrt()
    signed=p/norm[...,None]
    nfeat=(norm/scale[...,None]+1e-8).log().clamp(-18.,18.)
    ordinary=(norm/var.sqrt()[...,None]+1e-8).log().clamp(-18.,18.)
    return torch.cat([f,nfeat,ordinary],-1),p,signed,scale

class Anchor(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.net=nn.Sequential(nn.Linear(39,56),nn.SiLU(),nn.Linear(56,48),nn.SiLU(),nn.Linear(48,12))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,f,rms):
        ordinary=f[...,39:]
        f=f[...,:39]
        if self.arm in ('power','no_support'):
            f=f.clone()
            if self.arm=='no_support':
                # Full-history local variance replaces measured error as scale and for all directional magnitudes.
                f[...,28:]=ordinary
                rms=f[...,0].exp().sqrt()
                f[...,13:28]=0.
            else:
                for i in (13,18,23):f[...,i+1:i+5]=0.
        c=self.net(f)
        if self.arm=='blend':
            # Empirical, history and q convex combination, with S retained as fourth candidate through zero logit.
            logits=torch.cat([c[...,:3],torch.ones_like(c[...,:1])*2.5],-1)
            a=logits.softmax(-1)[...,:3]
            return torch.cat([a,c[...,3:11]*0],-1)
        a=rms[...,None]*(2*c[...,11:].tanh()).exp()*c[...,:11].tanh()
        if self.arm=='amplitude':a=torch.cat([a[...,:3],a[...,3:]*0],-1)
        return a

def action(net,f,p,unit,rms):
    a=net(f,rms);directions=p if net.arm=='blend' else unit
    return field((a[...,None]*directions).sum(-2))

class AnchorBatch:
    def __init__(self,arms,seeds,tag):
        self.history=SpectralHistory()
        self.nets={}
        for a in arms:
            for s in seeds:
                n=Anchor(a).cuda().eval()
                n.load_state_dict(torch.load(ROOT/f'anchor_{a}_{tag}_{s}.pt')['weights'])
                self.nets[a,s]=n
    def __call__(self,x,q,h,e):
        s=self.history.from_prior(x,h,e);out={'spectral_history':s}
        for hide in (True,False):
            models=[(a,j,n) for (a,j),n in self.nets.items() if (a=='x_only')==hide]
            if models:
                f,p,u,r=representation(x,e if hide else q,h,e,s)
                for a,j,n in models:out[f'{a}_{j}']=s+action(n,f,p,u,r)
        return out
