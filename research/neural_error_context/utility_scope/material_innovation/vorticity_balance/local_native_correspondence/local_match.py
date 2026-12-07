"""Retrieve signed, observed prefix errors with the same issued Native query."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from episode_model import UNIT, basis_context, coarse, stack
from prepare_prefix_direction import common_observed

ARMS=("patch_match","patch_wrong_keys","patch_additive","patch_history_query")
WIDTH=8


@dataclass
class Inputs:
    episode: object
    native_query: torch.Tensor
    historical_query: torch.Tensor

    @property
    def anchor(self):
        return self.episode.anchor

    def __len__(self):
        return len(self.episode)

    def view(self, ids, arm):
        current, stage, pair, error, _ = self.episode.view(ids,arm)
        query = self.historical_query if arm=="patch_history_query" else self.native_query
        return current,stage,query[ids],pair,error,arm


def query_geometry(x,rates,native,history):
    past=coarse(common_observed(x,rates))
    ticks=(torch.arange(1,21,device=x.device)[None,:]*rates.long()[:,None]).to(x)*.02
    return tuple(basis_context(past,coarse(q),ticks) for q in (native,history))


def from_episode(ep,x,rates,native,history):
    return Inputs(ep,*query_geometry(x,rates,native,history))


def merge(a,b):
    return Inputs(stack(a.episode,b.episode),torch.cat((a.native_query,b.native_query)),
                  torch.cat((a.historical_query,b.historical_query)))


def sites(x):
    return x.permute(0,3,4,2,1)


def local_bank(field):
    n,c,t,h,w=field.shape
    frames=field.transpose(1,2).reshape(n*t,c,h,w)
    padded=F.pad(frames,(1,1,1,1),mode="replicate")
    cells=F.unfold(padded,3).view(n,t,c,9,h,w)
    return cells.permute(0,4,5,1,3,2).contiguous()


def swap_sites(bank):
    return bank.flip(4)


def affinity(query,key,arm):
    if arm=="patch_additive":
        q=query.unsqueeze(-2)
        return (q+key.unsqueeze(-3)).tanh().sum(dim=-1)/math.sqrt(WIDTH)
    return torch.einsum("nhwtd,nhwkd->nhwtk",query,key)/math.sqrt(WIDTH)


class Matcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.geometry=nn.Sequential(nn.Conv3d(12,14,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                    nn.Conv3d(14,WIDTH,(1,3,3),padding=(0,1,1)))
        self.content=nn.Sequential(nn.Conv3d(14,14,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(14,8,1))
        self.current=nn.Sequential(nn.Conv3d(24,16,3,padding=1),nn.SiLU(),
                                   nn.Conv3d(16,12,(3,1,1),padding=(3,0,0),dilation=(3,1,1)),nn.SiLU())
        self.clock=nn.Conv3d(12,WIDTH,1,bias=False)
        self.decode=nn.Sequential(nn.Conv3d(34,20,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                  nn.Conv3d(20,12,(3,1,1),padding=(1,0,0)),nn.SiLU(),nn.Conv3d(12,2,1))
        self.offset=nn.Parameter(torch.zeros(9))
        self.lag=nn.Parameter(torch.zeros(6))
        self.scale=nn.Parameter(torch.tensor(.7))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def retrieve(self, query, support, error, arm, visible=None):
        code=self.geometry(query)
        if visible is not None:
            code=code+self.clock(visible)
        q=F.layer_norm(sites(code),(WIDTH,))
        k=local_bank(self.geometry(support))
        k=F.layer_norm(k,(WIDTH,))
        if arm=="patch_wrong_keys":
            k=swap_sites(k)
        vals=self.content(torch.cat((support,error.asinh()),dim=1))
        v=local_bank(torch.cat((vals,error),dim=1)).flatten(3,4)
        logits=affinity(q,k.flatten(3,4),arm)
        positional=(self.lag[:support.shape[2],None]+self.offset[None,:]).flatten()
        mix=(logits*self.scale.exp()+positional).softmax(-1)
        summary=torch.einsum("nhwtk,nhwkd->ndthw",mix,v)
        return q,summary,mix

    def forward(self,current,stage,query,support,error,arm):
        visible=self.current(torch.cat((current,stage),dim=1))
        q,summary,mix=self.retrieve(query,support,error,arm,visible)
        local=torch.cat((visible,summary,q.permute(0,4,3,1,2),current[:,10:12],stage[:,-2:]),dim=1)
        point=UNIT*F.interpolate(self.decode(local),size=(20,32,64),mode="trilinear",align_corners=False)
        return point,summary,mix
