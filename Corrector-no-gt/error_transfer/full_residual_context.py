"""Global attention among patches from this episode's initial, issued and forecast velocities."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class PatchContext(nn.Module):
    def __init__(self,width,interaction):
        super().__init__()
        self.interaction=interaction
        self.heads=4
        self.past=nn.Linear(12,width)
        self.position=nn.Sequential(nn.Linear(4,width),nn.SiLU(),nn.Linear(width,width))
        self.norm=nn.LayerNorm(width)
        self.query=nn.Linear(width,width,bias=False)
        self.key=nn.Linear(width,width,bias=False)
        self.value=nn.Linear(width,width,bias=False)
        self.out=nn.Linear(width,width)
        nn.init.normal_(self.out.weight,std=.01)
        nn.init.zeros_(self.out.bias)
        yy,xx=torch.meshgrid(torch.linspace(-1,1,4),torch.linspace(-1,1,8),indexing="ij")
        spatial=torch.stack((xx,yy),-1).reshape(1,32,2)
        def locations(steps,role):
            time=torch.linspace(-1,1,steps)[:,None,None].expand(steps,32,1)
            return torch.cat((spatial.expand(steps,-1,-1),time,torch.full_like(time,role)),-1).flatten(0,1)
        self.register_buffer("coords",torch.cat([locations(4,-1.),locations(4,0.),locations(20,1.)]))
        ids=torch.arange(20).repeat_interleave(32)
        self.register_buffer("other_leads",torch.cat((torch.zeros(640,256,dtype=torch.bool),ids[:,None]!=ids[None]),1))

    def old(self,v,mean):
        # Preserve the signed five physical samples within each historical patch token.
        n=len(v)
        q=F.avg_pool2d(v.flatten(1,2),8,8).reshape(n,2,4,5,4,8)
        q=q.permute(0,2,4,5,1,3).reshape(n,4,32,10)
        return self.past(torch.cat((q,mean[:,None].expand(-1,4,-1,-1)),-1)).flatten(1,2)

    def forward(self,z,initial,h,mu,speed):
        n=len(initial)
        mean=F.avg_pool2d(mu[:,:,0]/speed[:,0],8,8).flatten(2).transpose(1,2)
        current=F.avg_pool2d(z,4,4).reshape(n,20,-1,32).permute(0,1,3,2).flatten(1,2)
        tokens=torch.cat((self.old(initial,mean),self.old(h,mean),current),1)
        tokens=self.norm(tokens+self.position(self.coords)[None])
        def heads(v):
            return v.reshape(n,-1,self.heads,v.shape[-1]//self.heads).transpose(1,2)
        q=heads(self.query(tokens[:,-640:]))
        k=heads(self.key(tokens))
        a=q@k.transpose(-1,-2)/math.sqrt(q.shape[-1])
        if self.interaction=="independent":
            a=a.masked_fill(self.other_leads[None,None],float("-inf"))
        y=(a.softmax(-1)@heads(self.value(tokens))).transpose(1,2).reshape(n,640,-1)
        msg=self.out(y).reshape(n*20,4,8,-1).permute(0,3,1,2)
        return z+F.interpolate(msg,size=z.shape[-2:],mode="bilinear",align_corners=False)
