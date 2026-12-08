"""Use a shifted issue made from 20 fully observed frames; the next 8 are already measured."""
import torch
from torch import nn
from .window import pooled


def shifted(simple,previous,current):
    history=torch.cat([previous[:,:,-8:],current[:,:,:12]],2).contiguous()
    return simple.issue(history)[0]


def spectra(h,b,p,second):
    anchor=h[:,:,-1:]
    common=torch.cat([h[:,:,-8:]-anchor,pooled(p-anchor).unflatten(1,(2,5)),
                      pooled(p-b).unflatten(1,(2,5))],2)
    error=h[:,:,-8:]-second[:,:,:8]
    overlap=second[:,:,8:]-p[:,:,:12]
    control_e=h[:,:,12:]-h[:,:,11:19]
    control_o=p[:,:,1:13]-p[:,:,:12]
    def fft(z):
        return torch.fft.rfft2(z.flatten(1,2)/.02,norm="ortho").flatten(2).transpose(1,2).contiguous()
    return tuple(fft(z) for z in (common,error,overlap,control_e,control_o))


class Staggered(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.w1=nn.Parameter(torch.randn(4,76,32,2)*.055)
        self.w2=nn.Parameter(torch.zeros(4,32,40,2))
        self.scale=nn.Parameter(torch.ones(4,32))
        self.offset=nn.Parameter(torch.zeros(4,32))
        r=(torch.fft.fftfreq(32)[:,None].square()+torch.fft.rfftfreq(64)[None,:].square()).sqrt()
        self.register_buffer("bands",torch.bucketize(r.flatten(),torch.tensor([.07,.16,.32])))

    def forward(self,views):
        common,defect,overlap,control_e,control_o=views
        e=defect if self.kind in ("V-FULL","V-DEF") else control_e
        o=overlap if self.kind in ("V-FULL","V-OVER") else control_o
        x=torch.cat([common,e,o],-1)
        # A shared complex phase rotation commutes with channel mixing and magnitude gating.
        w1,w2=torch.view_as_complex(self.w1.contiguous()),torch.view_as_complex(self.w2.contiguous())
        latent=torch.einsum("bnc,ncw->bnw",x,w1[self.bands])
        gate=torch.sigmoid(self.scale[self.bands]*torch.log1p(latent.abs())+self.offset[self.bands])
        out=torch.einsum("bnw,nwc->bnc",latent*gate,w2[self.bands])
        k=out.transpose(1,2).reshape(len(x),40,32,33)
        return .02*torch.fft.irfft2(k,s=(32,64),norm="ortho").unflatten(1,(2,20))
