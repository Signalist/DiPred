"""End-to-end native direction correction in the 20-frame temporal frequency basis."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class SpectralResidual(nn.Module):
    ARMS=('phase','real','direct','history')
    def __init__(self,arm):
        super().__init__()
        if arm not in self.ARMS:raise ValueError(arm)
        self.arm=arm
        self.context=nn.Sequential(nn.Conv2d(44,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,16,3,padding=1),nn.SiLU())
        self.decoder=nn.Sequential(nn.Conv2d(53,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,16,1))
        nn.init.zeros_(self.decoder[-1].weight);nn.init.zeros_(self.decoder[-1].bias)

    def forward(self,x,z,h,return_parts=False):
        if self.arm=='history':
            z=z[:,:,[0,1,2,3,3,2,1]]
            d=torch.stack((z[:,:,2]-z[:,:,3],z[:,:,3]-z[:,:,1],z[:,:,0]-z[:,:,2]),2)
        else:
            d=z[:,:,[4,5,6]]-z[:,:,[3,2,1]]
        m=x.mean(2,keepdim=True)
        power=(x-m).square().mean(2)
        scale=(F.avg_pool2d(power,7,1,3,count_include_pad=False)+.02*power.mean((-2,-1),True)+1e-12).sqrt().unsqueeze(2)
        prior=(x-m)/scale
        pp=(z-m.unsqueeze(2))/scale.unsqueeze(2)
        center=(h-m)/scale
        xx=torch.fft.rfft(prior,dim=2,norm='ortho')
        zz=torch.fft.rfft(pp,dim=3,norm='ortho')
        hh=torch.fft.rfft(center,dim=2,norm='ortho')
        dd=torch.fft.rfft(d/scale.unsqueeze(2),dim=3,norm='ortho')
        dd=dd*(8*torch.tanh(dd.abs()/8)/dd.abs().clamp_min(1e-9))

        n,c,k,y,w=xx.shape
        hist=torch.cat((prior.asinh().flatten(1,2),(m/scale).squeeze(2).asinh(),scale.log().squeeze(2)),1)
        ctx=self.context(hist)[:,None].expand(-1,k,-1,-1,-1)
        field=lambda v:torch.cat((v.real,v.imag),1)
        freq=torch.linspace(0,1,k,device=x.device)[None,:,None,None,None].expand(n,-1,1,y,w)
        inp=torch.cat((ctx,field(xx).transpose(1,2).asinh(),field(hh).transpose(1,2).asinh(),
                       field(zz.flatten(1,2)).transpose(1,2).asinh(),freq),2)
        coeff=self.decoder(inp.flatten(0,1)).reshape(n,k,2,8,y,w).permute(0,2,3,1,4,5)
        free=torch.complex(coeff[:,:,0],coeff[:,:,1])
        real=coeff[:,:,2:5].tanh()
        imag=coeff[:,:,5:].tanh()
        if self.arm=='real':
            more=(((real+imag)/math.sqrt(2))*dd).sum(2)
        elif self.arm=='direct':
            more=torch.complex(real.sum(2),imag.sum(2))/math.sqrt(3)
        else:
            more=(torch.complex(real,imag)*dd).sum(2)
        free_physical=scale*torch.fft.irfft(free,n=20,dim=2,norm='ortho')
        native_physical=scale*torch.fft.irfft(more,n=20,dim=2,norm='ortho')
        field=h+free_physical+native_physical
        if return_parts:
            return field,free_physical,native_physical,more
        return field

