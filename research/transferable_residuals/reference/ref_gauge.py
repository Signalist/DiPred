import torch
from torch import nn
from torch.nn import functional as F
from ref_model import Block,UNIT

class GaugeNet(nn.Module):
    def __init__(self,arm):
        super().__init__(); self.arm=arm; width=48
        self.hist=nn.Conv2d(44,width,3,padding=1)
        self.ref=nn.Conv2d(40,width,3,padding=1,bias=False)
        self.core=nn.Sequential(*[Block(width,d) for d in (1,2,4)])
        self.out=nn.Conv2d(width,40,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,x,q):
        if x.shape!=q.shape or x.shape[1:]!=(2,20,32,64):raise ValueError('expected matching physical windows')
        m=x.mean(2,keepdim=True)
        h=(x-m).square().mean((2,3,4),keepdim=True).clamp_min(1e-12).sqrt()
        a=(q-m).square().mean((2,3,4),keepdim=True).clamp_min(1e-12).sqrt()
        u=(q-m)/(h if self.arm=='normraw' else a)
        logh=(h/UNIT).log().squeeze(2).expand(-1,-1,32,64)
        obs=torch.cat((m[:,:,0]/.1,logh,((x-m)/h).flatten(1,2)),1)
        z=self.hist(obs.contiguous(memory_format=torch.channels_last))+self.ref(u.flatten(1,2).contiguous(memory_format=torch.channels_last))
        d=self.out(self.core(F.silu(z))).float().reshape_as(x)
        if self.arm=='gauge_amp':
            d=d.mean((-1,-2),keepdim=True)*u
        return m+h*(u+d)
