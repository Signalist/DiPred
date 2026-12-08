"""End-to-end prediction from a low-rank historical innovation. No future inputs."""
import math
import torch
from torch import nn

UNIT=.025
RANK=4
CONTEXT=130

def center(x):
    return x-x.mean(-1,keepdim=True)

def pixels(v):
    return v.permute(0,3,4,1,2).reshape(-1,40)

def inputs(h,b,p,r,j):
    """Only available fields: observed/issued history, native forecast, anchor, previous innovation."""
    hm=h.mean(2,keepdim=True)
    pm=p.mean(2,keepdim=True)
    features=[pixels(v-v.mean(2,keepdim=True))/UNIT for v in (h,b,p)]
    for v in (hm,pm,(pm-hm),torch.roll(hm,-1,-1)-hm,torch.roll(hm,-1,-2)-hm):
        features.append(v[:,:,0].permute(0,2,3,1).reshape(-1,2)/(.2 if v is hm or v is pm else UNIT))
    c=torch.cat(features,1)
    return c,pixels(r)/UNIT

class Projection(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.features=nn.Sequential(nn.Linear(CONTEXT,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.output=nn.Linear(32,40*(1+2*RANK))
        with torch.no_grad():
            self.output.weight.mul_(.1)
            self.output.bias.zero_()
            nn.init.orthogonal_(self.output.bias[40:40+40*RANK].view(40,RANK))
            nn.init.orthogonal_(self.output.bias[40+40*RANK:].view(40,RANK))

    def maps(self,c):
        raw=self.output(self.features(c))
        bias,d,g=raw.split([40,40*RANK,40*RANK],1)
        bias=center(bias.reshape(-1,2,20)).flatten(1)
        d=d.reshape(-1,40,RANK)
        g=g.reshape(-1,2,20,RANK)
        return bias,d,(g-g.mean(2,keepdim=True)).flatten(1,2)

    def forward(self,c,r,ablate=False,return_state=False):
        bias,d,g=self.maps(c)
        if self.arm=='mean':
            r=r.reshape(-1,2,20).mean(2,keepdim=True).expand(-1,-1,20).reshape(-1,40)
        if ablate:
            r=torch.zeros_like(r)
        rhs=d.transpose(1,2)@r.unsqueeze(-1)
        if self.arm=='direct':
            z=rhs
        else:
            gram=d.transpose(1,2)@d
            z=torch.linalg.solve(gram+torch.eye(RANK,device=d.device),rhs)
        pred=bias+(g@z).squeeze(-1)
        return (pred,bias,d,g,z) if return_state else pred

    @torch.no_grad()
    def issue(self,h,r,b,p,j,ablate=False):
        c,x=inputs(h,b,p,r,j)
        delta=torch.cat([self(ci,xi,ablate) for ci,xi in zip(c.split(2048),x.split(2048))])
        return p+UNIT*delta.reshape(len(h),32,64,2,20).permute(0,3,4,1,2)
