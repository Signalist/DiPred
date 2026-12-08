"""Predict residual states from lawful observed support and issued forecast features."""

from math import sqrt

import torch
from torch import nn

from edge_state import expand
from episode_model import UNIT

ARMS = ("driven_recurrent", "matched_parallel", "initial_only", "motion_recurrent")
WIDTH = 12


class DrivenState(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(18, 16, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU(),
                                   nn.Conv3d(16, WIDTH, 1))
        self.support_key = nn.Conv3d(6, WIDTH, (1, 3, 3), padding=(0, 1, 1))
        self.support_value = nn.Conv3d(8, WIDTH, (1, 3, 3), padding=(0, 1, 1))
        self.initial = nn.Conv2d(WIDTH+6, WIDTH, 3, padding=1)
        self.message = nn.Sequential(nn.Conv3d(2*WIDTH, WIDTH, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU())
        self.past_query = nn.Conv3d(WIDTH, WIDTH, 1)
        self.past_key = nn.Conv3d(WIDTH, WIDTH, 1)
        self.drive = nn.Sequential(nn.Conv3d(2*WIDTH, WIDTH, 1), nn.SiLU())
        self.transition = nn.Conv2d(2*WIDTH, 2*WIDTH, 3, padding=1)
        self.decoder = nn.Sequential(nn.Conv3d(2*WIDTH, WIDTH, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU(),
                                     nn.Conv3d(WIDTH, 2, 1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def prefixes(self, query, seed):
        memory = torch.cat((seed.unsqueeze(2), query), dim=2)
        key, seek = self.past_key(memory), self.past_query(query)
        value = memory
        affinity = torch.einsum("ncthw,ncshw->ntshw", seek, key) / sqrt(WIDTH)
        lead = torch.arange(query.shape[2], device=query.device)
        time = torch.arange(memory.shape[2], device=query.device)
        invalid = time[None, :] > lead[:, None]
        weights = affinity.masked_fill(invalid[None, :, :, None, None], -torch.inf).softmax(2)
        return torch.einsum("ntshw,ncshw->ncthw", weights, value)

    def update(self, memory, drive):
        proposal, gate = self.transition(torch.cat((memory, drive), dim=1)).chunk(2, dim=1)
        mix = gate.sigmoid()
        return (1 - mix) * memory + mix * proposal.tanh(), mix

    def condition(self, data, ids, arm):
        observed = data.support_motion if arm == "motion_recurrent" else data.support_error
        measurements = data.support_key[ids]
        v = self.support_value(torch.cat((measurements, observed[ids]), dim=1)).tanh()
        issued = data.query[ids]
        q = self.query(issued)
        score = torch.einsum("ncthw,ncshw->ntshw", q, self.support_key(measurements)) / sqrt(WIDTH)
        condition = torch.einsum("ntshw,ncshw->ncthw", score.softmax(2), v)
        local = self.message(torch.cat((q, condition), dim=1))
        # Query channels 10–15 encode the observed level, trend and activity.
        seed = self.initial(torch.cat((issued[:, 10:16, 0], v.mean(2)), dim=1)).tanh()
        prefix = self.prefixes(local, seed)
        drive = self.drive(torch.cat((local, prefix), dim=1))
        return drive, prefix, seed

    def forward(self, data, ids, arm, *, reset=False, detach=False):
        drive, prefix, seed = self.condition(data, ids, arm)
        if arm == "matched_parallel":
            n, c, t, h, w = drive.shape
            past = prefix.transpose(1, 2).reshape(n*t, c, h, w)
            current = drive.transpose(1, 2).reshape(n*t, c, h, w)
            state, gate = self.update(past, current)
            state, gate = (x.reshape(n, t, c, h, w).transpose(1, 2) for x in (state, gate))
        else:
            z = seed
            states, gates = [], []
            for t, g in enumerate(drive.unbind(2)):
                memory = seed if reset else z
                live = drive[:, :, 0] if arm == "initial_only" else g
                z, gate = self.update(memory, live)
                states.append(z)
                gates.append(gate)
                if detach:
                    z = z.detach()
            state, gate = torch.stack(states, dim=2), torch.stack(gates, dim=2)
        increment = UNIT * expand(self.decoder(torch.cat((drive, state), dim=1)))
        return data.anchor[ids] + increment, increment, state, gate


@torch.inference_mode()
def predict(model, data, arm, **kwargs):
    groups = torch.arange(len(data), device=data.anchor.device).split(8)
    parts = [model(data, ids, arm, **kwargs)[:2] for ids in groups]
    return tuple(torch.cat(segment) for segment in zip(*parts))
