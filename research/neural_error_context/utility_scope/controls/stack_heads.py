"""Conventional seven-forecast controls with explicitly limited hypothesis classes."""
import torch
from torch import nn
from torch.nn import functional as F
from band_transfer import matrices

def activity(x):
    mean=x.mean(2,keepdim=True)
    power=lambda u:u.square().mean((2,3,4)).clamp_min(1e-12)
    base=power(x-mean)
    feats=[base.log(),power(x).log(),(power(x[:,:,-4:]-mean)/base).log()]
    for lag in (1,2,4,8,12):
        feats.append((power(x[:,:,lag:]-x[:,:,:-lag])/base).log())
    feats += [(power(x[:,:,-4:]-x[:,:,-8:-4])/base).log(),(power(x[:,:,-4:].mean(2,True)-mean)/base).log()]
    return torch.cat(feats,1).clamp(-24,24)

class Activity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(20,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,7))
    def forward(self,x,bank):
        w=self.net(activity(x)).softmax(-1)
        return (w[:,None,:,None,None,None]*bank).sum(2)

class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.ctx=nn.Sequential(nn.Conv2d(44,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,16,3,padding=1),nn.SiLU())
        self.logits=nn.Sequential(nn.Conv2d(45,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,14,1))
    def forward(self,x,bank):
        n,c,j,t,h,w=bank.shape
        m=x.mean(2,True)
        var=(x-m).square().mean(2)
        scale=(F.avg_pool2d(var,7,1,3,count_include_pad=False)+.02*var.mean((-2,-1),True)+1e-12).sqrt().unsqueeze(2)
        z=((bank-m.unsqueeze(2))/scale.unsqueeze(2))
        hist=(x-m)/scale
        ctx=self.ctx(torch.cat([hist.asinh().flatten(1,2),scale.squeeze(2).log().clamp(-18,10),(m/scale).squeeze(2).asinh()],1))
        diff=z-torch.cat([hist[:,:,-1:,None].expand(-1,-1,j,1,-1,-1),z[:,:,:,:-1]],3)
        def reshape(v):return v.permute(0,3,1,2,4,5).reshape(n*t,c*j,h,w)
        lead=torch.linspace(0,1,t,device=x.device).view(1,t,1,1,1).expand(n,-1,-1,h,w)
        inp=torch.cat([ctx[:,None].expand(-1,t,-1,-1,-1).flatten(0,1),reshape(z.asinh()),reshape(diff.asinh()),lead.flatten(0,1)],1)
        weights=self.logits(inp).reshape(n,t,c,j,h,w).softmax(3)
        return (weights*bank.permute(0,3,1,2,4,5)).sum(3).transpose(1,2)

def transform(z,m):
    n,c,j,t,h,w=z.shape
    z=z.reshape(n,c,j,t,h//8,8,w//8,8).permute(0,1,3,4,6,2,5,7)
    return (m@z@m.T).flatten(-2)

def invert(cf,m):
    n,c,t,ph,pw,k=cf.shape
    z=m.T@cf.reshape(n,c,t,ph,pw,8,8)@m
    return z.permute(0,1,2,3,5,4,6).reshape(n,c,t,ph*8,pw*8)

class LocalBand(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits=nn.Sequential(nn.Linear(27,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,7))
    def forward(self,x,bank):
        m,zones=matrices(x.device)
        mu=x.mean(2,True)
        c=transform(bank-mu.unsqueeze(2),m)
        hist=transform((x-mu).unsqueeze(2),m).squeeze(-2)
        out=torch.empty_like(c[...,0,:])
        rms=lambda a:a.square().mean(-1).clamp_min(1e-12).sqrt()
        for iz,mask in enumerate(zones):
            mask=mask.flatten()
            v=c[...,mask]
            observed=hist[...,mask]
            vol=rms(observed).square().mean(2,True).clamp_min(1e-12).sqrt()
            last=observed[:,:, -1:].unsqueeze(-2)
            dev=v-v[...,2:3,:]
            relative=lambda a: (rms(a)/vol.unsqueeze(-1)).clamp_min(1e-8).log()
            inertial=rms(observed[:,:,1:]-observed[:,:,:-1]).mean(2,True)
            lead=torch.linspace(0,1,v.shape[2],device=v.device)[None,None,:,None,None]
            expand=lambda value:value.expand(v.shape[:-2]).unsqueeze(-1)
            angle=(v*last).mean(-1)/(rms(v)*rms(last))
            f=torch.cat([relative(v),relative(dev),angle.clamp(-1,1),expand(vol.log()),expand((inertial/vol).clamp_min(1e-8).log()),expand((rms(last).squeeze(-1)/vol).clamp_min(1e-8).log()),expand(lead),expand(vol.new_tensor(iz/3)),expand(torch.arange(2,device=x.device).view(1,2,1,1,1))],-1)
            weights=self.logits(f.clamp(-24,24)).softmax(-1)
            out[...,mask]=(weights.unsqueeze(-1)*v).sum(-2)
        return mu+invert(out,m)

HEADS={'activity':Activity,'spatial':Spatial,'band':LocalBand}
