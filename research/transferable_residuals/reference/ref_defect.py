"""Horizon-shared physical defect readout. No future field is an input to the law."""
import torch
from torch import nn
from torch.nn import functional as F
from ref_model import UNIT
from ref_law import LocalLaw,law_load

class DefectNet(nn.Module):
    def __init__(self,arm,train_init=False):
        super().__init__()
        self.arm=arm
        if arm=='law_defect':
            self.law=law_load() if train_init else LocalLaw().requires_grad_(False)
        self.enc=nn.Conv2d(21,32,3,padding=1)
        self.body=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,1))
        self.read=nn.Conv2d(32,2,1)
        nn.init.zeros_(self.read.weight);nn.init.zeros_(self.read.bias)
    @property
    def hist(self):
        return self.enc
    def forward(self,x,q):
        if q.shape!=x.shape or x.shape[1:]!=(2,20,32,64):
            raise ValueError('expected X and q as [batch,2,20,32,64]')
        mean=x.mean(2,keepdim=True)
        prefix=torch.cat((x[:,:,-3:],q),2)
        prev3,prev2,prev=[prefix[:,:,j:j+20] for j in range(3)]
        if self.arm=='law_defect':
            taps=[p.transpose(1,2).flatten(0,1) for p in (prev3,prev2,prev)]
            with torch.no_grad():f=self.law(*taps).reshape(len(q),20,2,32,64).transpose(1,2)
        else:f=2*prev-prev2
        context=torch.cat((mean/.1,(x[:,:,-1:]-mean)/UNIT,(x[:,:,-1:]-x[:,:,-5:-4])/UNIT,
                    (x[:,:,-1:]-x[:,:,-10:-9])/UNIT,(x-mean).square().mean(2,keepdim=True).sqrt()/UNIT),1)
        t=torch.linspace(0,1,20,device=x.device)[None,None,:,None,None].expand(len(x),1,20,32,64)
        inputs=torch.cat((context.expand(-1,-1,20,-1,-1),(q-mean)/UNIT,(q-prev)/UNIT,
            (prev-prev2)/UNIT,(prev2-prev3)/UNIT,(q-f)/UNIT,t),1)
        feat=inputs.transpose(1,2).flatten(0,1).contiguous(memory_format=torch.channels_last)
        h=F.silu(self.enc(feat))
        d=self.read(h+self.body(h)).float().reshape(len(x),20,2,32,64).transpose(1,2)
        return q+UNIT*d
