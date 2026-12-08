"""Learn a bounded complex latent update for each Fourier mode of a physical forecast."""
import torch
from torch import nn


def coordinates(h,b,p,prior):
    a=h[:,:,-1:];src=torch.cat([h-a,p-a,b-p,prior],2)
    x=torch.fft.rfft2(src.flatten(1,2)/.02,norm="ortho").flatten(2).transpose(1,2).contiguous()
    v=torch.fft.rfft2((h-h.mean(2,keepdim=True))/.02,norm="ortho").flatten(3).permute(0,3,1,2)
    def coherence(lag):
        l,r=v[:,:,:,:-lag],v[:,:,:,lag:]
        scale=(l.abs().square().mean(3)*r.abs().square().mean(3)).clamp_min(1e-12).sqrt()
        z=(l.conj()*r).mean(3)/scale
        return torch.cat([z.real,z.imag],2)
    c=torch.cat([coherence(1),coherence(2),torch.log1p(v.abs().square().mean(3))],2)
    return x,c


class Poles(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.recurrent=kind=="F-POLE"
        fy,fx=torch.meshgrid(torch.fft.fftfreq(32),torch.fft.rfftfreq(64),indexing="ij")
        radial=torch.bucketize((fy.square()+fx.square()).sqrt(),torch.tensor([.07,.16,.32]))
        group=radial*2+(fy.abs()>fx).long()
        self.register_buffer("band",group.flatten())
        self.proj=nn.Parameter(torch.randn(8,122,32,2)*.048)
        self.decode=nn.Parameter(torch.zeros(8,32,42,2))
        self.gate=nn.Sequential(nn.Linear(10,20),nn.SiLU(),nn.Linear(20,36))

    def forward(self,x,c,reset_state=False):
        enc=torch.einsum("bnc,ncw->bnw",x,torch.view_as_complex(self.proj)[self.band])
        gate=self.gate(c)
        z=enc*torch.sigmoid(gate[:,:,:32]+torch.log1p(enc.abs()))
        amp=.995*torch.sigmoid(gate[:,:,32:34]);phase=torch.pi*torch.tanh(gate[:,:,34:])
        pole=torch.polar(amp,phase)
        out=torch.einsum("bnw,nwo->bno",z,torch.view_as_complex(self.decode)[self.band])
        drives=out[:,:,2:].unflatten(2,(2,20));prev=out[:,:,:2];parts=[]
        for t in range(20):
            current=drives[:,:,:,t]+pole*prev
            parts.append(current)
            prev=current if self.recurrent and not reset_state else drives[:,:,:,t]
        modes=torch.stack(parts,-1).permute(0,2,3,1).reshape(len(x),40,32,33)
        return .02*torch.fft.irfft2(modes,s=(32,64),norm="ortho").unflatten(1,(2,20))
