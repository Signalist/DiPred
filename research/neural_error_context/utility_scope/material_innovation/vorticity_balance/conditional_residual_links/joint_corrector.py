"""Learn signed local latent links using the normal one-issue inputs."""

from dataclasses import dataclass

import torch
from torch import nn

from edge_state import expand
from episode_model import UNIT
from joint_data import LAGS, TILE, descriptors, tile_mean, tiles

ARMS = ("aligned_recurrent","aligned_parallel","mismatch_recurrent")
WIDTH = 16


@dataclass
class Features:
    frame: torch.Tensor
    shared: torch.Tensor
    edge: dict
    anchor: torch.Tensor


@torch.no_grad()
def features(item):
    p = item.prior
    observation = torch.cat((p.support_key,p.support_error,p.support_motion),dim=1)
    shared,edge = descriptors(p.query,item.clean,observation)
    history = tile_mean(observation).mean(1,keepdim=True).expand(-1,20,-1,-1,-1)
    terminal = (tiles(item.clean[:,-1])/UNIT).asinh()
    frame = torch.cat((tile_mean(p.query),terminal,history),dim=-1)
    return Features(frame,shared,edge,p.anchor)


def unfold_velocity(value):
    n,t,h,w,k = value.shape
    assert k==2*TILE**2
    return (value.reshape(n,t,h,w,2,TILE,TILE).permute(0,4,1,2,5,3,6)
            .reshape(n,2,t,h*TILE,w*TILE))


class LinkCorrector(nn.Module):
    def __init__(self,frame_dim,edge_dim):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(frame_dim,WIDTH,3,padding=1),nn.SiLU(),
                                   nn.Conv3d(WIDTH,WIDTH,(3,1,1),padding=(1,0,0)),nn.SiLU())
        self.edge = nn.Sequential(nn.Linear(edge_dim,WIDTH),nn.SiLU(),
                                  nn.Linear(WIDTH,WIDTH),nn.SiLU())
        self.transport = nn.Linear(WIDTH,WIDTH)
        self.gate = nn.Linear(WIDTH,WIDTH)
        self.decode = nn.Sequential(nn.Linear(3*WIDTH,2*WIDTH),nn.SiLU(),nn.Linear(2*WIDTH,2*TILE**2))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)
        edge_order = [(t,t-lag) for lag in LAGS for t in range(1+lag,20)]
        self.incoming = tuple(tuple((j,s) for j,(r,s) in enumerate(edge_order) if r==t) for t in range(20))

    def forward(self,pack,idx,arm,parallel_override=False):
        mismatch = arm=="mismatch_recurrent"
        recurrent = arm!="aligned_parallel" and not parallel_override
        local = self.query(pack.frame[idx].permute(0,4,1,2,3)).permute(0,2,3,4,1)
        pair = "lead_mismatch" if mismatch else "aligned"
        edge = self.edge(torch.cat((pack.shared[idx],pack.edge[pair][idx]),dim=-1))
        gate = self.gate(edge).tanh()
        state,conditions = [],[]
        for i,links in enumerate(self.incoming):
            frame = local[:,i]
            if links:
                send = torch.stack([state[t] if recurrent else local[:,t] for _,t in links],dim=1)
                ids = [e for e,_ in links]
                proposal = (gate[:,ids]*self.transport(send).tanh()).mean(1)
                state.append(frame+proposal)
                conditions.append(edge[:,ids].mean(1))
            else:
                state.append(frame)
                conditions.append(torch.zeros_like(frame))
        state = torch.stack(state,dim=1)
        condition = torch.stack(conditions,dim=1)
        delta = UNIT*expand(unfold_velocity(self.decode(torch.cat((local,state,condition),dim=-1))))
        return pack.anchor[idx]+delta,delta,state,gate


@torch.inference_mode()
def predict(model,inputs,arm,**kwargs):
    order = torch.arange(len(inputs.anchor),device=inputs.anchor.device)
    return torch.cat([model(inputs,ids,arm,**kwargs)[0] for ids in order.split(8)])
