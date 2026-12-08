"""Read a projected common signed error without constraining the correction."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn

from aux_pair import observed_inputs, pair_errors
from edge_state import expand
from episode_model import UNIT, coarse
from phase_response import AGES_04, cells, field_from_cells, issue, prefixes, unit

ARMS = ("orthogonal_common","single_auxiliary","matched_motion","reordered_common")
WIDTH = 12


def match_direction(value,reference):
    norm = reference.norm(dim=-1,keepdim=True)
    movable = value.norm(dim=-1,keepdim=True)>1e-10
    matched = torch.where(movable,unit(value)*norm,reference)
    torch.testing.assert_close(matched.norm(dim=-1),norm[...,0],rtol=3e-10,atol=2e-12)
    return matched


@torch.no_grad()
def future_inputs(models,x,point,rate):
    path = coarse(torch.cat((x,point),dim=2))
    lead = torch.arange(20,40,device=x.device)
    offset = torch.arange(5,0,-1,device=x.device)
    stride = (2/rate).long()
    indices = lead[None,:,None]-stride[:,None,None]*offset
    assert int(indices.min())>=0 and (indices<lead[None,:,None]).all()
    packet = prefixes(path,indices)
    return tuple(issue(model,packet) for model in models)


@dataclass
class SharedStates:
    anchor: torch.Tensor
    query: torch.Tensor
    keys: torch.Tensor
    state: dict

    def __len__(self):
        return len(self.anchor)


@torch.no_grad()
def prepare(models,x,rate,prior):
    _,prefix,target = observed_inputs(x,rate)
    a,b,e_a,_,mean,diff,orth = pair_errors(models,prefix,target)
    last = prefix[:,:,:,-1].transpose(1,2).double()
    y = target.double()
    norm = mean.norm(dim=1,keepdim=True)
    diff_norm = diff.norm(dim=1,keepdim=True)
    elapsed = -x.new_tensor(AGES_04)[None,None,:,None,None].expand_as(norm)/10
    context = torch.cat((y,a,b,last,norm,diff_norm),dim=1)
    key = torch.cat(((context/UNIT).asinh(),elapsed),dim=1).to(x)
    support = (orth,cells(e_a),cells(y-last),orth.flip(1))
    state = {arm:(field_from_cells(match_direction(v,orth))/UNIT).asinh().to(x)
             for arm,v in zip(ARMS,support)}
    q_a,q_b = future_inputs(models,x,prior.anchor,rate)
    q_mean = .5*(q_a+q_b)-coarse(prior.anchor)
    q_diff = .5*(q_b-q_a)
    query = torch.cat((prior.query,(q_mean/UNIT).asinh(),(q_diff/UNIT).asinh()),dim=1)
    return SharedStates(prior.anchor,query,key,state)


class SharedErrorHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(22,16,3,padding=1),nn.SiLU(),nn.Conv3d(16,WIDTH,1))
        self.key = nn.Conv3d(11,WIDTH,(1,3,3),padding=(0,1,1))
        self.value = nn.Sequential(nn.Conv3d(13,16,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(16,WIDTH,1))
        self.decode = nn.Sequential(nn.Conv3d(2*WIDTH,16,3,padding=1),nn.SiLU(),nn.Conv3d(16,2,1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self,pack,ids,arm):
        q = self.query(pack.query[ids])
        law = pack.keys[ids]
        key = self.key(law)
        value = self.value(torch.cat((law,pack.state[arm][ids]),dim=1))
        weight = (torch.einsum("ncthw,ncshw->ntshw",q,key)/sqrt(WIDTH)).softmax(2)
        state = torch.einsum("ntshw,ncshw->ncthw",weight,value)
        correction = UNIT*expand(self.decode(torch.cat((q,state),dim=1)))
        return pack.anchor[ids]+correction,correction,state,weight
