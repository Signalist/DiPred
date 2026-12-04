import torch
from torch import nn


class LongHead(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.pool=nn.Sequential(nn.Conv2d(40,12,1),nn.SiLU(),nn.Conv2d(12,20,1))
        self.trunk=nn.Sequential(nn.Conv2d(123,24,1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),
                                 nn.SiLU(),nn.Conv2d(24,24,3,padding=2,dilation=2),nn.SiLU())
        nout=40 if kind=="direct" else 2 if kind=="anchor_only" else 42
        self.head=nn.Conv2d(24,nout,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,h0,h,b,f,age,mu,sd,edit=None):
        x=((h0-mu)/sd).flatten(1,2)
        a=self.pool(x).softmax(1).unsqueeze(1)
        anchor=(a*h0).sum(2,keepdim=True)
        drift=anchor-f.mean(2,keepdim=True)
        age=age.reshape(-1,1,1,1).expand(-1,-1,*x.shape[-2:])
        ctx=torch.cat([x,((b-mu)/sd).flatten(1,2),((f-b)/.02).flatten(1,2),drift.squeeze(2)/.02,age],1)
        out=self.head(self.trunk(ctx))
        if self.kind=="direct":
            return .02*out.reshape_as(f),torch.zeros_like(f)
        free=torch.zeros_like(f) if self.kind=="anchor_only" else .02*out[:,:40].reshape_as(f)
        if self.kind=="recent" or edit=="replace":
            drift=(a*h).sum(2,keepdim=True)-f.mean(2,keepdim=True)
        change=out[:,-2:].unsqueeze(2)*drift
        return free,torch.zeros_like(f) if edit=="no_operator" else change.expand_as(f)
