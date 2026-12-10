"""Decode a free velocity residual with capacity-matched stage and point cues."""
import torch
from torch import nn
from torch.nn import functional as F

from stage_data import refill
from differential_model import DefectField

ARMS=("stage","final","last","shifted","history")


def point_packets(q):
    """Three spatial views derived solely from already-issued point forecasts."""
    n,t,_,h,w=q.shape
    view=F.avg_pool2d(q.flatten(0,1).sinh(),2).reshape(n,t,-1,h//2,w//2)
    b,v,c=view[:,:,28:30],view[:,:,8:10],view[:,:,32:34]
    db,dv,dc=view[:,:,30:32],view[:,:,22:24],view[:,:,34:36]
    return torch.stack([torch.cat(g,2) for g in ((b-c,db-dc,db),(v-c,dv-dc,dv),(v-b,dv-db,dc))],2).asinh()


class StageAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(6,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,8,3,padding=1),nn.SiLU())
        self.key=nn.Conv2d(12,8,1)
        self.gate=nn.Conv2d(16,8,1)
        self.stage_bias=nn.Parameter(torch.zeros(3,8))
        self.read=nn.Sequential(nn.Conv2d(16,8,1),nn.SiLU())

    def forward(self,q,packet):
        n,t,stage,channels,h,w=packet.shape
        flat=packet.reshape(n*t*stage,channels,h,w)
        x=self.stem(flat).reshape(n*t,stage,8,h,w)
        fused=torch.cat((q[:,:,8:10],q[:,:,22:24],q[:,:,28:36]),2)
        key=self.key(F.avg_pool2d(fused.flatten(0,1),2))
        shared=key[:,None].expand(-1,stage,-1,-1,-1)
        logits=self.gate(torch.cat((x,shared),2).flatten(0,1)).reshape(n*t,stage,8,h,w)
        weight=(logits.float()+self.stage_bias[None,:,:,None,None]).softmax(1).to(x.dtype)
        agg=(weight*x).sum(1)
        z=self.read(torch.cat((agg,key),1))
        physical=F.interpolate(z,scale_factor=2.,mode="bilinear",align_corners=False)
        return physical.reshape(n,t,8,2*h,2*w),weight.float().mean((0,2,3,4))


class StageField(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm=arm
        self.adapter=StageAdapter()
        self.core=DefectField("direct")
        self.core.frame[0]=nn.Conv2d(47,20,1)

    def forward(self,hist,support,q,center,scale,stage,details=False):
        if self.arm in ("final","history"):
            packet=point_packets(q)
        elif self.arm=="last":
            packet=stage[:,:,-1:].expand(-1,-1,3,-1,-1,-1)
        elif self.arm=="shifted":
            packet=stage.roll((4,8),dims=(-2,-1))
        else:
            packet=stage
        if packet is None:
            raise ValueError("Stage-conditioned arm requires the original stage maps")
        features,attention=self.adapter(q,packet)
        prefix,error=support.split(6,dim=3)
        support=torch.cat((prefix,torch.zeros_like(error)),3)
        modified=torch.cat((q,features.to(q.dtype)),2)
        if details:
            pred,coarse,local,state=self.core(hist,support,modified,center,scale,details=True)
            return pred,coarse,local,state,attention
        return self.core(hist,support,modified,center,scale)


def batch(data,index,arm,withdraw=False):
    xonly=arm=="history" or withdraw
    h,s,q,H,c,patch=[data[k][index].cuda(non_blocking=True).float() for k in
                     ("hist","memory","history_issue" if xonly else "issue","center","scale","patch")]
    q=refill(q,patch,history=xonly)
    stage=None if arm in ("final","history") else data["stage"][index].cuda(non_blocking=True).float()
    return (h,s,q,H,c,stage),data["y"][index].cuda(non_blocking=True)
