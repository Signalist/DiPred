"""Equal-size causal prefix and retained-state coefficient heads."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def rank(arm):
    return 0 if arm == "prefix" else 4 if arm == "recurrent4" else 1


class LeadState(nn.Module):
    def __init__(self, context_size, local_size, width=24):
        super().__init__()
        self.width = width
        self.initial = nn.Conv2d(43, width, 3, padding=1)
        self.context = nn.Linear(context_size, width)
        self.encode = nn.Linear(local_size + width, width)
        self.spatial = nn.Conv2d(width, width, 3, padding=1)
        self.update = nn.Linear(3 * width, 2 * width)
        self.decode = nn.Linear(2 * width, 2)
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)

    def step(self, token, memory):
        v = memory.reshape(-1, *memory.shape[-3:]).movedim(-1, 1)
        around = F.avg_pool2d(v, 3, stride=1, padding=1, count_include_pad=False)
        around = around.movedim(1, -1).reshape_as(memory)
        change, retain = self.update(torch.cat((token, memory, around), dim=-1)).chunk(2, dim=-1)
        return torch.lerp(change.tanh(), memory, retain.sigmoid())

    def forward(self, context, local, scale, memory_length, intervention=None):
        seed = self.initial(context[..., :43].movedim(-1, 1)).movedim(1, -1).tanh()
        common = self.context(context)[:, None].expand(*local.shape[:-1], -1)
        token = F.silu(self.encode(torch.cat((common, local), -1)))
        stacked = token.flatten(0, 1).movedim(-1, 1)
        spatial = self.spatial(stacked).movedim(1, -1).reshape_as(token)
        token = token + F.silu(spatial)
        if memory_length:
            previous = [seed]
            states = []
            for current in token.unbind(1):
                candidates = previous[-memory_length:]
                if len(candidates) == 1:
                    memory = candidates[0]
                else:
                    candidates = torch.stack(candidates, dim=-2)
                    logits = (current[..., None, :] * candidates).sum(-1) / math.sqrt(self.width)
                    memory = (candidates * logits.softmax(-1)[..., None]).sum(-2)
                if intervention == "reset":
                    memory = seed
                elif intervention == "detach" and states:
                    memory = memory.detach()
                state = self.step(current, memory)
                states.append(state)
                previous.append(state)
            hidden = torch.stack(states, dim=1)
        else:
            q = token.movedim(1, -2)
            k = torch.cat((seed[:, None], token[:, :-1]), dim=1).movedim(1, -2)
            logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.width)
            future = torch.ones(logits.shape[-2:], device=token.device, dtype=torch.bool).triu(1)
            memory = (logits.masked_fill(future, -torch.inf).softmax(-1) @ k).movedim(-2, 1)
            hidden = self.step(token, memory)
        coefficient = self.decode(torch.cat((token, hidden), dim=-1)).tanh() * scale[:, None, ..., None]
        return coefficient, hidden
