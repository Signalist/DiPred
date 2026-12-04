"""Matched physical-field readouts. All learned corrections use pre-issue observations only."""
import torch
from torch import nn
import torch.nn.functional as F
from research.corrector_simple_baseline.model import SimpleCorrector
from research.revealed_residual_ts.model import Readout, coefficients
from research.diffusion_ts.model import sample
from research.residual_mechanism.common import base_model
from .data import BB

def conv(a,b,k=3):
    return nn.Conv2d(a,b,k,padding=k//2)

def flat(x):
    return x.flatten(1,2)

class Direct(nn.Module):
    def __init__(self,kind,scale,seed,width=32):
        super().__init__()
        self.kind=kind;self.width=width;self.omit_history=False;self.direct_state=kind=="state"
        self.depth=int(kind[3:]) if kind.startswith("mem") else 1
        self.scale=scale
        norm=torch.load(BB/"normalization.pt",map_location="cpu")
        self.register_buffer("mu",norm["mean"])
        self.register_buffer("sd",norm["std"])
        if kind.startswith("conv3"):
            self.conv=nn.Conv2d(120,40,3)
            nn.init.zeros_(self.conv.weight);nn.init.zeros_(self.conv.bias)
            return
        if kind in ("scratch","warm"):
            self.local=SimpleCorrector()
            if kind=="warm":
                old,design,mu,sd=base_model(seed)
                assert design=="local" and torch.allclose(self.mu,mu.cpu()) and torch.allclose(self.sd,sd.cpu())
                self.local.load_state_dict(old.state_dict())
            return
        if kind in ("separate","lead") or kind.startswith("mem"):
            self.history=nn.Sequential(conv(42,width,1),nn.SiLU())
            self.back=nn.Sequential(conv(40,width,1),nn.SiLU())
            self.res=nn.Sequential(conv(40,width,1),nn.SiLU())
            self.merge=conv(4*width,width,1)
            if kind.startswith("mem"):
                self.recency=nn.Parameter(torch.zeros(8,width))
        else:
            self.merge=conv(122,width,1)
        self.local=nn.Sequential(conv(width,width),nn.SiLU(),conv(width,width))
        self.coarse=nn.Sequential(nn.Conv2d(width,width,4,stride=2,padding=1),nn.SiLU(),
                   conv(width,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=2,dilation=2),nn.SiLU())
        if kind=="attention":
            self.key=conv(4,12,1)
            self.value=conv(4,12,1)
            self.query=conv(width,20*12,1)
            self.time_key=nn.Parameter(torch.randn(20,12)*.05)
            self.read=conv(12,2,1)
            nn.init.zeros_(self.read.weight);nn.init.zeros_(self.read.bias)
        if kind=="lead":
            self.lead=nn.Embedding(20,width)
            self.out=nn.Conv2d(width,2,1)
        else:self.out=conv(width,40,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)

    def forward(self,h,b,mem,mask):
        if self.kind.startswith("conv3"):
            from .linear import features
            if self.kind=="conv3_none":mem=torch.zeros_like(mem)
            x=features(h,b,mem,self.scale,self.mu)[:,1:]
            y=self.conv(F.pad(x,(1,1,1,1),mode="replicate")).reshape_as(b)*self.scale
            return y+self.mu-b if self.kind=="conv3_state" else y
        if self.kind in ("warm","scratch"):
            return self.local((h-self.mu)/self.sd,(b-self.mu)/self.sd)*.02
        endpoint=h[:,:,-1:]
        observed=torch.cat([flat((h-endpoint)/self.scale),((endpoint-self.mu)/self.sd).squeeze(2)],1)
        future=flat((b-endpoint)/self.scale)
        past=mem/self.scale
        if self.kind=="none" or self.omit_history:past=torch.zeros_like(past)
        if self.kind=="mean":past=past.mean(3,keepdim=True).expand_as(past)
        if hasattr(self,"history"):
            hcode=self.history(observed);bcode=self.back(future)
            rcode=self.res(past.reshape(-1,40,*b.shape[-2:])).reshape(len(b),self.depth,-1,*b.shape[-2:])
            if self.kind.startswith("mem"):
                logits=self.recency[:self.depth][None].expand(len(b),-1,-1)
                weights=logits.masked_fill(~mask[:,:,None],-1e4).softmax(1)*mask[:,:,None]
                rcode=(rcode*weights[:,:,:,None,None]).sum(1)
            else:rcode=rcode[:,0]
            x=self.merge(torch.cat([hcode,bcode,rcode,bcode*rcode],1))
        else:x=self.merge(torch.cat([observed,future,flat(past[:,0])],1))
        x=F.silu(x)
        x=F.silu(x+self.local(x)+F.interpolate(self.coarse(x),size=x.shape[-2:],mode="bilinear",align_corners=False))
        if self.kind=="lead":
            z=F.silu(x[:,None]+self.lead.weight[None,:,:,None,None])
            y=self.out(z.flatten(0,1)).reshape(len(b),20,2,*b.shape[-2:]).transpose(1,2)
        else:y=self.out(x).reshape_as(b)
        if self.kind=="attention":
            # Each future lead attends to all observed leads. Keys and values
            # retain spatial location, and the query depends on the frozen forecast.
            seq=torch.cat([(h-endpoint)/self.scale,past[:,0]],1).transpose(1,2)
            seq=F.avg_pool2d(seq.flatten(0,1),2)
            shape=(len(h),20,12,*seq.shape[-2:])
            keys=self.key(seq).reshape(shape)+self.time_key[None,:,:,None,None]
            values=self.value(seq).reshape(shape)
            queries=self.query(F.avg_pool2d(x,2)).reshape(shape)
            prob=(torch.einsum("bjchw,bkchw->bjkhw",queries,keys)/12**.5).softmax(2)
            read=self.read(torch.einsum("bjkhw,bkchw->bjchw",prob,values).flatten(0,1))
            read=F.interpolate(read,size=b.shape[-2:],mode="bilinear",align_corners=False)
            y=y+read.reshape(len(b),20,2,*b.shape[-2:]).transpose(1,2)
        if self.direct_state:return self.mu+self.sd*y-b
        if self.kind=="increment":return endpoint+self.scale*y-b
        return y*self.scale

class ResidualTS(nn.Module):
    depth=1
    def __init__(self,kind,prior,scale,width=32):
        super().__init__()
        self.kind=kind;self.prior=prior.eval().requires_grad_(False);self.scale=scale
        self.depth=prior.depth
        self.net=Readout(width)
    def context(self,h,b,m,mask):
        with torch.no_grad():d=self.prior(h,b,m,mask)
        return ((h-self.prior.mu)/self.prior.sd,(b-self.prior.mu)/self.prior.sd,d/self.scale)
    def losses(self,h,b,m,mask,y,t,nh,nf):
        k=m[:,0]/self.scale;r=(y-b)/self.scale
        a,s=coefficients(t)
        known=k if self.kind=="clean_ts" else a*k+s*nh
        left,right=self.net(known,a*r+s*nf,self.context(h,b,m,mask),t)
        return (left-k).square().mean(),(right-r).square().mean()
    def draw(self,h,b,m,mask,noises,draws=1):
        k=m[:,0]/self.scale;c=self.context(h,b,m,mask)
        if draws>1:
            repeat=lambda v:v.repeat(draws,1,1,1,1)
            c=tuple(repeat(v) for v in c);k=repeat(k);b=repeat(b)
        def denoise(ks,z,unused,t):
            return self.net(k if self.kind=="clean_ts" else ks,z,c,t)
        future,_=sample(denoise,k,b,*noises,2,0.)
        return future*self.scale
