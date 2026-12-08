"""Spatial residual-state identification and direct prediction in physical coordinates."""
import torch
from torch import nn
from torch.nn import functional as F

KINDS={"S-LT":(False,"teacher"),"S-LR":(False,"roll"),"S-NT":(True,"teacher"),
       "S-NR":(True,"roll"),"S-D":(True,"direct")}


def inputs(h,b,s):
    a=h[:,:,-1:]
    parts=[(b-a)/.02,(s-b)/.02,(s-s[:,:,:1])/.02,(s-s.roll(1,2))/.02]
    parts[-1][:,:,0]=0
    for k in (0,7,14,18): parts.append(((h[:,:,k:k+1]-a)/.02).expand_as(s))
    parts.append((h.mean(2,keepdim=True)/.15).expand_as(s))
    return torch.cat(parts,1).transpose(1,2).contiguous()


class State(nn.Module):
    def __init__(self,kind,width=16):
        super().__init__()
        self.nonlinear,self.mode=KINDS[kind]
        self.encode=nn.Conv2d(18,width,3,padding=1)
        self.context=nn.Conv2d(width,width,3,padding=2,dilation=2)
        self.initial=nn.Conv2d(width,2,1)
        self.state=nn.Conv2d(2,width,3,padding=1,bias=False)
        self.read=nn.Conv2d(width,2,1)
        self.skip=nn.Parameter(torch.tensor(.65))
        for layer in [self.read,self.initial]:
            nn.init.normal_(layer.weight,std=.01);nn.init.zeros_(layer.bias)

    def act(self,x): return F.silu(x) if self.nonlinear else x

    def prepare(self,u):
        n,t=u.shape[:2]
        a=self.context(self.act(self.encode(u.flatten(0,1))))
        return a.unflatten(0,(n,t)),self.initial(self.act(a)).unflatten(0,(n,t))

    def advance(self,ctx,last):
        return self.skip*last+self.read(self.act(ctx+self.state(last)))

    def forward(self,u,teacher=None):
        ctx,initial=self.prepare(u)
        p=initial[:,0];out=[p]
        for j in range(1,ctx.shape[1]):
            last=initial[:,j-1] if self.mode=="direct" else p
            if teacher is not None: last=teacher[:,:,j-1]
            p=self.advance(ctx[:,j],last);out.append(p)
        return torch.stack(out,2)
