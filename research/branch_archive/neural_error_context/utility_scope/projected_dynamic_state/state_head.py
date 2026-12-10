"""A matched family of spatial states with a physical constrained output."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from block_data import BLOCK, BLOCKS, direction, mixture, project
from context_data import SIGNED
from strict_motion import MOTION, motion_only

WIDTH = 16
ARMS = {"signed_recurrent":(True,SIGNED),"signed_parallel":(False,SIGNED),"motion_recurrent":(True,MOTION),
        "history_query_recurrent":(True,SIGNED)}


@dataclass
class Packet:
    x: torch.Tensor
    anchor: torch.Tensor
    unit: torch.Tensor
    phase: object
    difference: torch.Tensor


@torch.no_grad()
def pack(rows,data,points,alpha,history_query=False):
    h,n = (v.cuda() for v in points)
    a = mixture(h,n,alpha)
    fields = dict(x=data["x"],native=h if history_query else data["native"],strict_history=h,
                  frozen_blend=a,error=data["error"])
    summary = motion_only(fields,rows,"frozen_blend")
    delta = F.avg_pool3d(n-h,(1,4,4))
    diff_input = (delta/summary.scale).asinh()
    return Packet(data["x"].cuda(),a,direction(n-h),summary,diff_input)


class BlockHead(nn.Module):
    def __init__(self,C):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(C+4,WIDTH,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                   nn.Conv3d(WIDTH,WIDTH,(3,1,1),padding=(1,0,0)),nn.SiLU())
        self.key = nn.Conv3d(3,WIDTH,(1,3,3),padding=(0,1,1))
        self.value = nn.Conv3d(3,WIDTH,(1,3,3),padding=(0,1,1))
        self.initialize = nn.Conv2d(4,WIDTH,3,padding=1)
        self.transition = nn.Conv2d(2*WIDTH,WIDTH,3,padding=1)
        self.gate = nn.Conv2d(2*WIDTH,WIDTH,1)
        self.decode = nn.Sequential(nn.Conv3d(3*WIDTH,WIDTH,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                    nn.Conv3d(WIDTH,8,1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def context(self,local,support):
        age = torch.linspace(-1.,0.,steps=4,device=support.device,dtype=support.dtype)[None,None,:,None,None]
        memory = torch.cat((support,age.expand_as(support[:,:1])),1)
        weights = (torch.einsum("bcthw,bcshw->btshw",local,self.key(memory))/WIDTH**.5).softmax(2)
        return torch.einsum("btshw,bcshw->bcthw",weights,self.value(memory))

    def read_prefix(self,current,past):
        memory = torch.stack(past,dim=2)
        weights = ((current[:,:,None]*memory).sum(1,keepdim=True)/WIDTH**.5).softmax(2)
        return (weights*memory).sum(2)

    def forward(self,data,idx,arm):
        recur,key = ARMS[arm]
        p = data.phase
        local = self.query(torch.cat((p.shared[idx],p.phase[key][idx],data.difference[idx]),1))
        align = self.context(local,p.support[key][idx])
        q = (local+align).unflatten(2,(BLOCKS,BLOCK)).mean(3)
        x = F.avg_pool3d(data.x[idx,:,-2:],(1,4,4)).flatten(1,2)
        init = self.initialize((x/p.scale[idx,:,0]).asinh()).tanh()
        past = [init]
        states = []
        for j,current in enumerate(q.unbind(2)):
            context = past[-1] if recur else self.read_prefix(current,past)
            joined = torch.cat((current,context),1)
            weight = self.gate(joined).sigmoid()
            state = (1-weight)*context+weight*self.transition(joined).tanh()
            states.append(state)
            past.append(state if recur else current)
        state = torch.stack(states,2)
        out = self.decode(torch.cat((local,align,state.repeat_interleave(BLOCK,2)),1))
        n,c,t,h,w = out.shape
        vel = F.pixel_shuffle(out.transpose(1,2).reshape(n*t,c,h,w),2)
        vel = F.interpolate(vel,size=data.anchor.shape[-2:],mode="bilinear",align_corners=False)
        vel = vel.reshape(n,t,2,*data.anchor.shape[-2:]).transpose(1,2)*p.scale[idx]
        d = project(vel,data.unit[idx])
        return data.anchor[idx]+d,d,state


@torch.inference_mode()
def forecast(net,data,arm):
    idx = torch.arange(len(data.anchor),device=data.anchor.device)
    return torch.cat([net(data,i,arm)[0] for i in idx.split(12)])
