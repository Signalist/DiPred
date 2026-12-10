"""Condition a zero-mean residual state on cross-lead relations in the issued forecast."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from local_context_operator import SCALE,pool

MODES = ("graph_signed","graph_motion","graph_mispaired","node_signed","node_motion","stationary_signed")


def inputs(part, fixed):
    a,e,_,q = part["features"]
    motion = part["motion"]
    e_power = e.square().mean(dim=2,keepdim=True)
    present = motion.square().mean(dim=2,keepdim=True) > 1e-16
    torch.testing.assert_close(e_power[present],motion.square().mean(dim=2,keepdim=True)[present],
                               atol=1e-7,rtol=5e-4)
    delta = (pool(fixed-part["c"])/SCALE).asinh()
    rates = torch.as_tensor(part["rows"].rate.to_numpy(),device=q.device)
    return torch.cat((a,motion.asinh()),dim=1), e, motion, torch.cat((q,delta),dim=1), rates


def centered(x, dim):
    return x-x.mean(dim=dim,keepdim=True)


class CoupledState(nn.Module):
    def __init__(self):
        super().__init__()
        self.support = nn.Sequential(nn.Conv3d(14,12,3,padding=1),nn.SiLU(),nn.Conv3d(12,8,1))
        self.value = nn.Conv3d(2,8,(1,3,3),padding=(0,1,1),bias=False)
        self.query = nn.Sequential(nn.Conv3d(14,16,3,padding=1),nn.SiLU(),
                                   nn.Conv3d(16,16,(3,1,1),padding=(4,0,0),dilation=(4,1,1)),nn.SiLU())
        self.address = nn.Conv3d(16,8,1)
        self.decoder = nn.Sequential(nn.Conv3d(24,16,3,padding=1),nn.SiLU())
        self.drive = nn.Conv3d(16,2,1)
        self.coupling = nn.Conv3d(16,4,1)
        nn.init.zeros_(self.drive.weight)
        nn.init.zeros_(self.drive.bias)

    def _support_state(self, a,e,q):
        n,_,t,h,w = a.shape
        assert t == 12
        origin = torch.arange(1,4,device=a.device,dtype=a.dtype).repeat_interleave(4)
        lead = torch.arange(1,5,device=a.device,dtype=a.dtype).repeat(3)
        tags = torch.stack((origin/3,lead/4)).view(1,2,t,1,1).expand(n,-1,-1,h,w)
        key = self.support(torch.cat((a,e,tags),dim=1))
        query = self.query(q)
        address = self.address(query)
        affinity = torch.einsum("ncthw,ncshw->ntshw",address,key)/math.sqrt(key.shape[1])
        transfer = torch.einsum("ntshw,ncshw->ncthw",affinity.softmax(dim=2),self.value(e))
        return self.decoder(torch.cat((query,transfer),dim=1))

    def forward(self,a,e,m,q,rate,mode,inspect=False):
        if mode.endswith("motion"):
            e = m
        elif mode.endswith("mispaired"):
            e = e.roll(4,dims=2)
        elif mode not in MODES:
            raise ValueError(mode)
        state = self._support_state(a,e,q)
        grow = 1.5*self.coupling(state).sigmoid()
        if mode=="stationary_signed":
            grow = grow.mean(dim=2,keepdim=True).expand_as(grow)
        raw = centered(self.drive(state).permute(0,1,3,4,2),dim=-1)
        close, remote = (v.permute(0,1,3,4,2) for v in grow.chunk(2,dim=1))
        degree = torch.ones_like(raw)
        links = []
        for distance,weight in ((1,close),(2,remote),(4,remote)):
            link = 0.5*(weight[...,:-distance]+weight[...,distance:])
            if distance>1:
                mask = rate.eq(2 if distance==2 else 1).view(-1,1,1,1,1)
                link = link*mask
            degree = degree+F.pad(link,(0,distance))+F.pad(link,(distance,0))
            links.append((distance,link))
        if mode.startswith("node"):
            solution = raw/degree
            defect = solution.new_zeros(())
        else:
            matrix = torch.diag_embed(degree)
            for distance,link in links:
                matrix = matrix-torch.diag_embed(link,offset=distance)-torch.diag_embed(link,offset=-distance)
            solution = torch.linalg.solve(matrix,raw.unsqueeze(-1)).squeeze(-1)
            defect = ((matrix@solution.unsqueeze(-1)).squeeze(-1)-raw).abs().amax() if inspect else raw.new_zeros(())
        out = centered(solution,dim=-1).permute(0,1,4,2,3)
        update = F.interpolate(out,size=(20,32,64),mode="trilinear",align_corners=True)*SCALE
        return update,solution,grow,defect
