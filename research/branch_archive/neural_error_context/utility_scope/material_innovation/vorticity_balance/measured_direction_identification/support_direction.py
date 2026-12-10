"""An odd-in-state neural velocity correction on measured residual directions."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from local_context_operator import SCALE, pool

ARMS = ("unique_signed", "unique_mispaired", "unique_motion", "raw_signed")


def matrix(t):
    return t.permute(0, 3, 4, 1, 2).flatten(-2)


def field(t, template):
    n,c,times,h,w = template.shape
    return t.reshape(n,h,w,c,times).permute(0,3,4,1,2).contiguous()


def prepare(part, fixed):
    s, error, _, driver = part["features"]
    motion = part["motion"]
    examples = torch.cat((s, motion.asinh()), dim=1)
    direct = (pool(fixed-part["c"])/SCALE).asinh()
    query = torch.cat((driver,direct), dim=1)
    c0 = torch.ones_like(error)
    c0[:,1] = 0
    nuisance = torch.stack((matrix(motion), matrix(s[:,4:6].sinh()),
                            matrix(c0), matrix(c0.flip(dims=(1,)))), dim=-1).double()
    length = nuisance.norm(dim=-2,keepdim=True)
    nuisance = nuisance/length.clamp_min(1e-10)
    basis, singular, _ = torch.linalg.svd(nuisance,full_matrices=False)
    basis = basis * singular.gt(1e-5).unsqueeze(-2)

    def projected(z):
        v = matrix(z).double().unsqueeze(-1)
        remaining = v-basis@(basis.transpose(-1,-2)@v)
        assert (basis.transpose(-1,-2)@remaining).abs().amax().item() < 5e-8
        return remaining.squeeze(-1)

    original = projected(error)
    timing = projected(error.roll(4,dims=(2,)))
    reversed_motion = motion.reshape(*motion.shape[:2],3,4,*motion.shape[-2:]).flip((3,)).flatten(2,3)
    moved = projected(reversed_motion)
    norm = original.norm(dim=-1,keepdim=True)

    def matched(v):
        magnitude = v.norm(dim=-1,keepdim=True)
        # A missing direction remains absent in cells where this descriptor has zero norm.
        result = v * (norm / magnitude.clamp_min(1e-10))
        valid = magnitude.gt(1e-10)
        torch.testing.assert_close(result.norm(dim=-1,keepdim=True)[valid], norm[valid],
                                   atol=3e-8, rtol=3e-8)
        return field(result.to(error),error),valid.float().mean().item()

    raw = matrix(error).double()
    pairs = {"unique_signed":matched(original), "unique_mispaired":matched(timing),
             "unique_motion":matched(moved), "raw_signed":matched(raw)}
    diagnostic = dict(unique_to_raw_energy=(original.square().sum()/raw.square().sum()).item(),
                      **{f"present_{k}":v[1] for k,v in pairs.items()})
    return examples,query,{k:v[0] for k,v in pairs.items()},diagnostic


class OddCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.keys = nn.Sequential(nn.Conv3d(12,12,3,padding=1),nn.SiLU(),nn.Conv3d(12,8,1))
        self.query = nn.Sequential(nn.Conv3d(14,16,3,padding=1),nn.SiLU(),
                                   nn.Conv3d(16,16,(3,1,1),dilation=(4,1,1),padding=(4,0,0)),nn.SiLU())
        self.address = nn.Conv3d(16,8,1)
        self.value = nn.Conv3d(2,8,(1,3,3),padding=(0,1,1),bias=False)
        self.decode = nn.Sequential(nn.Conv3d(24,12,3,padding=1),nn.SiLU(),nn.Conv3d(12,2,1,bias=False))
        nn.init.zeros_(self.decode[-1].weight)

    def forward(self, examples, query, errors):
        n,_,t,h,w = examples.shape
        assert t==12
        origin = torch.arange(1,4,device=examples.device,dtype=examples.dtype).repeat_interleave(4)
        lead = torch.arange(1,5,device=examples.device,dtype=examples.dtype).repeat(3)
        position = torch.stack((origin/3,lead/4)).reshape(1,2,t,1,1).expand(n,-1,-1,h,w)
        keys = self.keys(torch.cat((examples,position),dim=1))
        q = self.query(query)
        address = self.address(q)
        match = torch.einsum("ncthw,ncshw->ntshw",address,keys)/math.sqrt(keys.shape[1])
        match = match.softmax(dim=2)
        values = torch.einsum("ntshw,ncshw->ncthw",match,self.value(errors))
        plus = self.decode(torch.cat((q,values),dim=1))
        minus = self.decode(torch.cat((q,-values),dim=1))
        signed = (plus-minus)*0.5
        return F.interpolate(signed,size=(20,32,64),mode="trilinear",align_corners=True)*SCALE, values
