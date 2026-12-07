"""Condition propagated velocity residual states on measured short-error relations."""

import torch
from torch import nn
from torch.nn import functional as F

from coupled_state import centered
from local_context_operator import SCALE

MODES = {"recurrent_oriented":"covariance_oriented","recurrent_reflected":"covariance_reflected",
         "recurrent_spectrum":"covariance_spectrum","recurrent_motion":"covariance_motion",
         "parallel_oriented":"covariance_oriented"}


def apply_relation(v,matrix,cos,sin):
    a,b = v.unbind(dim=2)
    rotated = torch.stack((cos*a-sin*b,sin*a+cos*b),dim=2)
    first = matrix[:,0,0,None]*rotated[:,:,0]+matrix[:,1,0,None]*rotated[:,:,1]
    second = matrix[:,0,1,None]*rotated[:,:,0]+matrix[:,1,1,None]*rotated[:,:,1]
    return torch.stack((cos*first+sin*second,cos*second-sin*first),dim=2)


class TransferState(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial = nn.Sequential(nn.Conv3d(12,12,3,padding=1),nn.SiLU(),nn.Conv3d(12,6,1))
        self.query = nn.Sequential(nn.Conv3d(14,16,3,padding=1),nn.SiLU(),
                                   nn.Conv3d(16,16,(3,1,1),padding=(4,0,0),dilation=(4,1,1)),nn.SiLU())
        self.source = nn.Conv3d(16,6,1)
        self.relation = nn.Conv3d(16,9,1)
        self.decode = nn.Sequential(nn.Conv3d(22,12,3,padding=1),nn.SiLU(),nn.Conv3d(12,2,1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self,a,e,q,cov,rate,recur,reset=False):
        n,_,t,h,w = q.shape
        seed = self.initial(torch.cat((a,e),dim=1))[:,:,-1].tanh().reshape(n,3,2,h,w)
        if reset:
            seed = torch.zeros_like(seed)
        field = self.query(q)
        carrier = self.source(field).reshape(n,3,2,t,h,w).tanh().unbind(dim=3)
        rotation,retain,mix = self.relation(field).chunk(3,dim=1)
        cos,sin = rotation.cos().unbind(dim=2),rotation.sin().unbind(dim=2)
        retain = (retain.sigmoid()*.8).unbind(dim=2)
        mixes = mix.sigmoid().unbind(dim=2)
        first = cov[:,4:8].reshape(n,2,2,h,w)
        fixed_clock = cov[:,12:16].reshape(n,2,2,h,w)
        rate = rate.eq(1).view(n,1,1,1,1)
        history,exogenous = [seed,seed],[seed,seed]
        for j,drive in enumerate(carrier):
            past = history if recur else exogenous
            previous = past[-1]
            other = torch.where(rate,past[-2],previous)
            one = apply_relation(previous,first,cos[j],sin[j])
            two = apply_relation(other,fixed_clock,cos[j],sin[j])
            linked = torch.lerp(one,two,mixes[j].unsqueeze(2))
            state = torch.lerp(drive,linked,retain[j].unsqueeze(2))
            history.append(state)
            exogenous.append(drive)
        path = torch.stack(history[2:],dim=3).flatten(1,2)
        trend = self.decode(torch.cat((field,path),dim=1))
        d = F.interpolate(centered(trend.double(),2).to(trend),size=(20,32,64),
                          mode="trilinear",align_corners=True)*SCALE
        return centered(d.double(),2).to(d),path
