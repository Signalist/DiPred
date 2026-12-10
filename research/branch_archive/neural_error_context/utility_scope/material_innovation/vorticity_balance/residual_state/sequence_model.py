"""Predict low-band velocity remaining after a frozen spatial correction."""

import torch
from torch import nn
from torch.nn import functional as F

from projected_phase import CUTS

ARMS = ("native_k1","native_k4","parallel","shifted_hindcast","motion_support","history_query","history_only")
MAIN = "native_k4"
WIDTH = 12
UNIT = .07


def low(field):
    return .5 * sum(field[...,i::2,j::2] for i,j in ((0,0),(0,1),(1,0),(1,1)))


def synthesize(field):
    return (.5*field).repeat_interleave(2,dim=-2).repeat_interleave(2,dim=-1)


def differences(a, first):
    return a-torch.cat((first,a[:,:,:-1]),dim=2)


def inputs(observed, center, query, hindcast, rate, arm):
    x = low(observed)
    c,b = low(center),low(query)
    e = low(hindcast)
    if arm=="shifted_hindcast":
        e = e.roll((4,8),dims=(-2,-1))
    if arm=="motion_support":
        m = torch.cat([differences(x[:,:,cut:cut+4],x[:,:,cut-1:cut]) for cut in CUTS],dim=2)
        magnitude = e.square().sum(1,keepdim=True).sqrt()
        e = m*magnitude/m.square().sum(1,keepdim=True).clamp_min(1e-20).sqrt()
    now = x[:,:,-1:]
    history = torch.cat((x.flatten(1,2),e.flatten(1,2)),dim=1)
    local = torch.cat((c-now,b-c,differences(c,now),differences(b,now)-differences(c,now)),dim=1)
    dt = torch.as_tensor(rate,dtype=x.dtype,device=x.device)[:,None,None,None,None]
    leads = torch.linspace(.05,1.,20,device=x.device,dtype=x.dtype)[None,None,:,None,None]
    timing = (dt*leads).expand(len(x),1,20,x.size(-2),x.size(-1))
    return (history/UNIT).asinh(),torch.cat(((local/UNIT).asinh(),timing),dim=1)


class ResidualState(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = nn.Conv2d(64,WIDTH,3,padding=1)
        self.local = nn.Conv3d(9,WIDTH,(3,3,3),padding=(1,1,1))
        self.full_window = nn.Conv2d(WIDTH*20,WIDTH*4,1)
        self.initial = nn.Conv2d(WIDTH*5,WIDTH*4,1)
        self.mix = nn.Conv2d(WIDTH*4,WIDTH,1)
        self.propagate = nn.Conv2d(WIDTH,WIDTH,3,padding=1,groups=WIDTH)
        self.recurrent = nn.Conv2d(WIDTH,WIDTH*3,1)
        self.frame = nn.Conv3d(WIDTH,WIDTH*3,1)
        self.decode = nn.Conv3d(WIDTH*3,WIDTH,(1,3,3),padding=(0,1,1))
        self.output = nn.Conv3d(WIDTH,2,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def evolve(self, memory, current):
        recent = self.propagate(self.mix(memory))
        u,r,g = self.recurrent(recent).chunk(3,dim=1)
        a,b,c = current.chunk(3,dim=1)
        gain = (u+a).sigmoid()
        value = (c+(r+b).sigmoid()*g).tanh()
        return recent + gain*(value-recent)

    def forward(self, history, current, arm):
        observed = F.silu(self.history(history))
        local = F.silu(self.local(current))
        full_window = self.full_window(local.flatten(1,2))
        memory = self.initial(torch.cat((observed,full_window),dim=1)).tanh().chunk(4,dim=1)
        encoded = self.frame(local)
        if arm=="parallel":
            n,c,t,h,w = encoded.shape
            z = torch.cat(memory,dim=1).repeat_interleave(t,dim=0)
            k = encoded.transpose(1,2).reshape(n*t,c,h,w)
            state = self.evolve(z,k).reshape(n,t,WIDTH,h,w).transpose(1,2)
        else:
            latent = []
            for q in encoded.unbind(2):
                past = (memory[-1],)*4 if arm=="native_k1" and latent else memory
                z = self.evolve(torch.cat(past,dim=1),q)
                latent.append(z)
                memory = (*memory[1:],z)
            state = torch.stack(latent,dim=2)
        seen = observed.unsqueeze(2).expand_as(local)
        decoded = F.silu(self.decode(torch.cat((state,local,seen),dim=1)))
        return self.output(decoded)*UNIT,state
