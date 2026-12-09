"""Full ordered windows and a separately transported, driven spatial latent field."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def observed(x,pooled):
    if pooled:
        return x.unflatten(2,(5,4)).mean(3).repeat_interleave(4,dim=2)
    return x


def scale_of(x):
    centered=x-x.mean(2,keepdim=True)
    # Window scale in physical units; smooth regional amplitude prevents division by a pointwise zero.
    rms=F.avg_pool2d(centered.square().mean((1,2))[:,None],5,stride=1,padding=2)
    return (.000004+rms).sqrt()


class DilatedConv(nn.Conv2d):
    explicit_bias=False

    def forward(self,x):
        if not self.explicit_bias:return super().forward(x)
        result=F.conv2d(x,self.weight,None,self.stride,self.padding,self.dilation,self.groups)
        return result+self.bias.view(1,-1,1,1)


class Closure(nn.Module):
    def __init__(self,kind,width=32):
        super().__init__()
        self.kind=kind;self.width=width
        self.pooled=kind=="POOL"
        self.persistent=kind in ("CARRY","DAMP","OPEN","FIXED","TEACHER","NOREVEAL")
        self.bounded=kind!="OPEN"
        latent=width//2
        self.front=nn.Conv2d(122,width,1)
        self.fine=nn.Conv2d(width,width,3,padding=1)
        self.coarse=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.SiLU(),
                                  DilatedConv(width,width,3,padding=2,dilation=2),nn.SiLU(),
                                  nn.Conv2d(width,width,3,padding=1))
        self.encoder=nn.Conv2d(width,latent,1)
        self.drive=nn.Conv2d(width,latent,1)
        self.rates=nn.Conv2d(width,latent,1)
        self.measurement=nn.Conv2d(40,latent,1,bias=False)
        self.fuse=nn.Conv2d(width+latent,width,3,padding=1)
        self.output=nn.Conv2d(width,40,1)
        self.linear=nn.Conv2d(120,40,1,bias=False)
        self.mix=nn.Conv2d(width,2,1)
        for m in (self.output,self.linear):nn.init.zeros_(m.weight)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.rates.weight)
        with torch.no_grad():
            self.rates.bias[:latent//2].fill_(math.log(.4/.6) if kind=="DAMP" else math.log(.98/.02))
            self.rates.bias[latent//2:].copy_(torch.linspace(-.6,.6,latent//2))

    def encode(self,h,b,p):
        h,b,p=[observed(v,self.pooled) for v in (h,b,p)]
        scale=scale_of(h);mu=h.mean(2,keepdim=True)
        x=torch.cat([h-mu,b-mu,p-b],1).flatten(1,2)/scale
        fine=F.silu(self.front(torch.cat([x,mu.squeeze(2)/.15],1)))
        fine=fine+F.silu(self.fine(fine))
        coarse=F.avg_pool2d(fine,4)
        coarse=coarse+self.coarse(coarse)
        return x,fine,coarse,scale

    def correct(self,h,b,p,state=None,anchor=None,initial_scale=None,mode="normal"):
        x,fine,coarse,scale=self.encode(h,b,p)
        encoded=self.encoder(coarse).tanh()
        anchor=encoded if anchor is None else anchor
        initial_scale=scale if initial_scale is None else initial_scale
        prev=state if state is not None and self.persistent else encoded
        if mode=="zero":prev=torch.zeros_like(encoded)
        if mode=="reset":prev=encoded
        if mode in ("freeze","initial"):prev=anchor
        logits,angle=self.rates(coarse).chunk(2,1)
        rho=logits.sigmoid();theta=math.pi*angle.tanh()
        a,beta=prev.chunk(2,1)
        cos,sin=theta.cos(),theta.sin()
        rotated=torch.cat([rho*(cos*a-sin*beta),rho*(sin*a+cos*beta)],1)
        z=rotated+.25*self.drive(coarse).tanh()
        if mode=="freeze":z=anchor
        if mode=="no-state":z=torch.zeros_like(encoded)
        context=F.interpolate(torch.cat([coarse,z],1),size=fine.shape[-2:],mode="bilinear",align_corners=False)
        feature=F.silu(fine+self.fuse(context))
        raw=self.output(feature)+self.linear(x)
        gate=self.mix(feature).sigmoid().repeat_interleave(20,1)
        delta=gate*(raw.tanh() if self.bounded else raw)*initial_scale
        pred=p+delta.unflatten(1,(2,20))
        diag=dict(rho=rho.mean(),z=z.square().mean().sqrt(),gate=gate.mean(),sat=(raw.abs()>2).float().mean(),
                  input=x.abs().amax(),increment=delta.square().mean().sqrt())
        if getattr(self,"record_fields",False):
            mean=lambda v:v.reshape(len(h),-1).mean(1)
            diag=dict(rho=mean(rho),rho_min=rho.flatten(1).min(1).values,rho_max=rho.flatten(1).max(1).values,
                      z=mean(z.square()).sqrt(),gate=mean(gate),gate_saturated=mean(((gate<.05)|(gate>.95)).float()),
                      readout_abs_above_two=mean((raw.abs()>2).float()),input=x.abs().flatten(1).max(1).values,
                      input_scale=mean(scale),anchor_scale=mean(initial_scale),increment=mean(delta.square()).sqrt())
        return pred,z,anchor,initial_scale,diag

    def reveal(self,z,issued,truth,scale,mode):
        if not self.persistent or self.kind=="NOREVEAL" or mode=="no-reveal":return z
        innovation=((truth-issued)/scale[:,None]).flatten(1,2)
        return z+.25*self.measurement(F.avg_pool2d(innovation,4)).tanh()

