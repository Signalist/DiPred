"""Sample-conditioned damped complex oscillators, read from a measured or issued history."""
import torch
from torch import nn
from torch.nn import functional as F


def modes(x):
    z=(x-x.mean(2,keepdim=True))/.02
    return torch.fft.rfft2(z,norm="ortho").flatten(3).permute(0,3,1,2).contiguous()


class Memory(nn.Module):
    def __init__(self,kind,width=12):
        super().__init__()
        self.anchored=kind=="M-ANCH";self.width=width
        self.encode=nn.Parameter(.065*torch.randn(4,40,width,2))
        self.decode=nn.Parameter(torch.zeros(4,width,2,2))
        self.local=nn.Parameter(torch.zeros(4,40,40,2))
        self.dynamics=nn.Sequential(nn.Linear(6,20),nn.SiLU(),nn.Linear(20,2*width))
        yy,xx=torch.meshgrid(torch.fft.fftfreq(32),torch.fft.rfftfreq(64),indexing="ij")
        self.register_buffer("band",torch.bucketize((yy.square()+xx.square()).sqrt().flatten(),torch.tensor([.07,.16,.32])))
        self.register_buffer("lead",torch.arange(1,21,dtype=torch.float))

    def forward(self,initial,current,issued,age):
        source=initial if self.anchored else current
        l,r=source[:,:,:,:-1],source[:,:,:,1:]
        power=source.abs().square().mean(3)
        corr=(l.conj()*r).mean(3)/(l.abs().square().mean(3)*r.abs().square().mean(3)).clamp_min(1e-12).sqrt()
        rate,phase=self.dynamics(torch.cat([torch.log1p(power),corr.real,corr.imag],2)).chunk(2,2)
        rate=-F.softplus(rate-4.);phase=torch.pi*torch.tanh(phase)
        offset=age.to(source.device)[:,None,None,None]*(20 if self.anchored else 0)
        t=offset+self.lead
        wave=torch.polar(torch.exp(rate[...,None]*t),phase[...,None]*t)
        enc=torch.einsum("bnc,nck->bnk",source.flatten(2),torch.view_as_complex(self.encode)[self.band])
        response=torch.einsum("bnkt,nkc->bnct",enc[...,None]*wave,torch.view_as_complex(self.decode)[self.band])
        direct=torch.einsum("bnc,nct->bnt",issued.flatten(2),torch.view_as_complex(self.local)[self.band]).unflatten(2,(2,20))
        out=(response+direct).permute(0,2,3,1).reshape(len(source),40,32,33)
        return .02*torch.fft.irfft2(out,s=(32,64),norm="ortho").unflatten(1,(2,20))
