"""Use earlier forecast errors entirely inside the observed prefix."""
import torch
from torch import nn
from torch.nn import functional as F
from ref_model import UNIT
from wave_model import Wave,restore
from ref_preq_probe import short_fields

class ProxyNet(nn.Module):
    def __init__(self,arm,train_init=False):
        super().__init__(); self.arm=arm
        self.wave=restore('prefix','local',42).cpu() if train_init else Wave('prefix','local')
        self.wave.requires_grad_(False)
        self.hist=nn.Sequential(nn.Conv2d(68,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,16,3,padding=1))
        self.encode=nn.Sequential(nn.Conv2d(25,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU())
        self.end=nn.Conv2d(32,6,1);nn.init.zeros_(self.end.weight);nn.init.zeros_(self.end.bias)
    @torch.no_grad()
    def condition(self,x):
        return short_fields(self.wave,x)
    def from_cache(self,x,q,fields):
        w,s=fields
        if self.arm=='proxy_physical':s=x[:,:,8:]-x[:,:,7:8]
        m=x.mean(2,keepdim=True);h=(x-m)/UNIT
        hist=self.hist(torch.cat((m[:,:,0]/.1,h.square().mean(2).sqrt(),h.flatten(1,2),(s/UNIT).flatten(1,2)),1).contiguous(memory_format=torch.channels_last))
        prev=torch.cat((x[:,:,-1:],q[:,:,:-1]),2)
        t=torch.linspace(0,1,20,device=x.device)[None,None,:,None,None].expand(len(x),1,20,32,64)
        inp=torch.cat((hist[:,:,None].expand(-1,-1,20,-1,-1),(w-q)/UNIT,(q-m)/UNIT,(q-prev)/UNIT,
                        (x[:,:,-1:]-m).expand_as(q)/UNIT,t),1)
        out=self.end(self.encode(inp.transpose(1,2).flatten(0,1).contiguous(memory_format=torch.channels_last))).float()
        a,b,g=out.reshape(len(x),20,6,32,64).transpose(1,2).split(2,1)
        values=g.transpose(1,2).flatten(0,1)
        high=values-F.avg_pool2d(F.pad(values,(1,1,1,1),mode='replicate'),3,1)
        return q+a.tanh()*(w-q)+b.tanh()*(m-q)+UNIT*high.reshape(len(x),20,2,32,64).transpose(1,2)
    def forward(self,x,q):
        return self.from_cache(x,q,self.condition(x))
