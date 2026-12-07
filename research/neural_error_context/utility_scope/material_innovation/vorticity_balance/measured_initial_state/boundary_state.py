"""Connect the observed velocity boundary to a freely learned future residual state."""

import torch
from torch import nn
from torch.nn import functional as F

from local_context_operator import SCALE,pool

MODES=("bridge_aligned","bridge_offset","bridge_motion","bridge_mispaired","bridge_parallel","bridge_motion_support")


def matched(direction,wanted):
    n,_,h,w=direction.shape
    d=direction.view(n,2,2,h,w)
    a=wanted.view(n,2,2,h,w)
    norms = d.square().sum(dim=2,keepdim=True).sqrt()
    goal = a.square().sum(dim=2,keepdim=True).sqrt()
    out=d*(goal/norms.clamp_min(1e-8))
    valid=norms>1e-8
    torch.testing.assert_close(out.square().sum(dim=2,keepdim=True).sqrt()[valid],goal[valid],rtol=3e-5,atol=3e-6)
    return out.flatten(1,2)


def raw_features(part,x,base):
    a,e,_,q=part["features"]
    u0,u1,u2,u4=(x[:,:,-j:-j+1] if j>1 else x[:,:,-1:] for j in (1,2,3,5))
    d1,d2,d3=(base[:,:,j:j+1] for j in (0,1,2))
    d0=3*d1-3*d2+d3
    dback=6*d1-8*d2+3*d3

    def field(*velocity):
        return pool(torch.cat(velocity,dim=1)).squeeze(2)/SCALE

    aligned=field(u0-d0,(u0-u1)-(d0-dback))
    offset=field(u0-d1,(u0-u1)-(d2-d1))
    motion=field(u0-u1,u1-u2)
    shifted=aligned.roll(shifts=(2,3),dims=(2,3))
    estimates={"bridge_aligned":aligned,"bridge_offset":matched(offset,aligned),
               "bridge_motion":matched(motion,aligned),"bridge_mispaired":matched(shifted,aligned),
               "bridge_parallel":aligned,"bridge_motion_support":aligned}
    known=field(u0,u0-u1,u1-u2,u0-u4).asinh()
    driver=torch.cat((q,(pool(base-part["c"])/SCALE).asinh()),dim=1)
    return known,estimates,a,e,part["motion"],driver


def select(data,mode):
    known,cases,a,e,motion,driver=data
    value=motion if mode=="bridge_motion_support" else e
    return known,cases[mode],a,value,driver


class BoundaryState(nn.Module):
    def __init__(self):
        super().__init__()
        self.support=nn.Sequential(nn.Conv3d(10,12,3,padding=1),nn.SiLU(),nn.Conv3d(12,6,1))
        self.seed=nn.Sequential(nn.Conv2d(18,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,8,1))
        self.query=nn.Sequential(nn.Conv3d(14,12,3,padding=1),nn.SiLU(),
                                 nn.Conv3d(12,12,(3,1,1),dilation=(4,1,1),padding=(4,0,0)),nn.SiLU())
        self.drive=nn.Conv3d(12,8,1)
        self.gate=nn.Conv2d(28,16,3,padding=1)
        self.out=nn.Sequential(nn.Conv3d(28,12,3,padding=1),nn.SiLU(),nn.Conv3d(12,2,1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self,known,bridge,a,e,forecast,mode,reset=False):
        evidence=self.support(torch.cat((a,e),dim=1))[:,:,-4:].mean(dim=2)
        init=self.seed(torch.cat((known,bridge.asinh(),evidence),dim=1)).tanh()
        q=self.query(forecast)
        active=torch.zeros_like(init) if reset else init
        previous=active
        states=[]
        drives=self.drive(q).tanh().unbind(dim=2)
        for t,query in enumerate(q.unbind(dim=2)):
            memory=drives[t-1] if mode=="bridge_parallel" and t else previous
            update,gate=self.gate(torch.cat((query,active,memory),dim=1)).chunk(2,dim=1)
            state=torch.lerp(memory,update.tanh(),gate.sigmoid())
            states.append(state)
            previous=state
        hidden=torch.stack(states,dim=2)
        read=self.out(torch.cat((q,hidden,active.unsqueeze(2).expand_as(hidden)),dim=1))
        correction=F.interpolate(read,size=(20,32,64),mode="trilinear",align_corners=True)*SCALE
        return correction,hidden
