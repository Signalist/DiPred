"""Matched neural readers in canonical band-envelope coordinates."""

import torch
from torch import nn


ARMS = {
    "signed_recurrent1": ("native", "signed", 1),
    "signed_recurrent4": ("native", "signed", 4),
    "signed_nonrecurrent": ("native", "signed", 0),
    "shifted_recurrent1": ("native", "shifted", 1),
    "empty_recurrent1": ("native", "empty", 1),
    "history_nonrecurrent": ("history", "signed", 0),
}


class EnvelopeReader(nn.Module):
    def __init__(self, width=20):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(17, width), nn.SiLU(), nn.Linear(width, width))
        self.initial = nn.Linear(width, width)
        self.spatial = nn.Linear(4 * width, width)
        self.cell = nn.GRUCell(width, width)
        self.read = nn.Linear(2 * width, 2)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)

    def forward(self, observed, current, projector, cap, memory):
        n,t,r,_ = current.shape
        index = torch.eye(r, dtype=current.dtype, device=current.device)[None,None].expand(n,t,-1,-1)
        features = torch.cat((current, observed, index), dim=-1)
        token = self.encode(features)
        interaction = self.spatial(token.flatten(2)).unsqueeze(2)
        instant = token + interaction
        start = torch.tanh(self.initial(instant.mean(1)))
        prefix = torch.cat((start.unsqueeze(1), instant),dim=1)[:,:t].cumsum(1)
        denom = torch.arange(1,t+1,device=current.device,dtype=current.dtype).reshape(1,-1,1,1)
        prefix = prefix / denom

        def update(x, past):
            return self.cell(x.reshape(-1,x.shape[-1]), past.reshape(-1,past.shape[-1])).reshape_as(x)

        if memory:
            state = []
            for k in range(t):
                available = state[max(0,k-memory):]
                if k < memory:
                    available = [start] * (memory-k) + available
                old = sum(available)/memory
                state.append(update(instant[:,k], old + prefix[:,k]))
            decoded = torch.stack(state, dim=1)
        else:
            decoded = update(instant, start.unsqueeze(1) + prefix)
        estimate = self.read(torch.cat((decoded, instant),dim=-1)).transpose(-1,-2).flatten(2)
        coordinate = (projector @ estimate.unsqueeze(-1)).squeeze(-1)
        energy = coordinate.norm(dim=-1)
        coordinate = coordinate * (cap/energy.clamp_min(1e-10)).clamp_max(1).unsqueeze(-1)
        return coordinate, decoded
