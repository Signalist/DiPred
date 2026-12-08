"""Match observed phase responses with legal issued query responses."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn

from edge_state import expand
from episode_model import UNIT
from phase_response import AGES_04, cells, encode_motion, field_from_cells, future_response, matched, observe

ARMS = ("phase_response", "rotated_response", "forecast_motion", "reordered_support")
WIDTH = 12


def matched_field(candidate, primary):
    first = cells(candidate)
    reference = cells(primary)
    substitute = matched(first,reference)
    torch.testing.assert_close(substitute.norm(dim=-1),reference.norm(dim=-1),rtol=3e-6,atol=1e-9)
    return field_from_cells(substitute)


@dataclass
class ResponseInputs:
    anchor: torch.Tensor
    raw_query: torch.Tensor
    contact: torch.Tensor
    value: dict
    query: dict

    def __len__(self):
        return len(self.anchor)


@torch.no_grad()
def prepare(model, x, rate, legal):
    support = observe(model,x,rate)
    a,b,c = future_response(model,x,legal.anchor,rate)
    error = support.error
    magnitude = error.norm(dim=1,keepdim=True)
    amp = support.phase.norm(dim=1,keepdim=True)
    age = -x.new_tensor(AGES_04)[None,None,:,None,None].expand_as(magnitude)/10
    fields = torch.cat((support.actual,support.actual-support.last,magnitude,amp),dim=1)
    keys = torch.cat((encode_motion(fields),age),dim=1)
    prior = (support.phase,support.rotated,support.motion,support.phase.flip(2))
    difference = (a,b,c,a)
    table = {}
    for arm,z in zip(ARMS,prior):
        direction = matched_field(z,support.phase)
        inner = (error*direction).sum(dim=1,keepdim=True)
        table[arm] = torch.cat((encode_motion(error),encode_motion(direction),(inner/UNIT**2).asinh()),dim=1)
    query = {arm:encode_motion(matched_field(z,a)) for arm,z in zip(ARMS,difference)}
    common_query = torch.cat((legal.query,encode_motion(a.norm(dim=1,keepdim=True))),dim=1)
    return ResponseInputs(legal.anchor,common_query,keys,table,query)


class ResponseHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(21,16,3,padding=1),nn.SiLU(),nn.Conv3d(16,WIDTH,1))
        self.key = nn.Conv3d(7,WIDTH,(1,3,3),padding=(0,1,1))
        self.value = nn.Sequential(nn.Conv3d(12,16,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(16,WIDTH,1))
        self.decoder = nn.Sequential(nn.Conv3d(2*WIDTH,16,3,padding=1),nn.SiLU(),nn.Conv3d(16,2,1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self,data,ids,arm):
        query = self.query(torch.cat((data.raw_query[ids],data.query[arm][ids]),dim=1))
        key = self.key(data.contact[ids])
        value = self.value(torch.cat((data.contact[ids],data.value[arm][ids]),dim=1))
        attention = (torch.einsum("ncthw,ncshw->ntshw",query,key)/sqrt(WIDTH)).softmax(2)
        context = torch.einsum("ntshw,ncshw->ncthw",attention,value)
        delta = UNIT*expand(self.decoder(torch.cat((query,context),dim=1)))
        return data.anchor[ids]+delta,delta,context,attention
