"""Spatial innovation state with a matching full-history parallel readout."""

import torch
from torch import nn
from torch.nn import functional as F

from actual_transfer_model import ActualPredictorReadout
from dictionary_head import energy, expand, normalized_fixed, tangent
from residual_coordinates import previous_clock

MODES = ("parallel_state", "recurrent_one", "recurrent_four")
CHANNELS = 6


def causal_summary(h, gate, seed, mode):
    if mode == "recurrent_four":
        offsets = torch.arange(4, device=h.device)
        past = [seed] * 4
        output = []
        for proposal, a in zip(h.unbind(2), gate.unbind(2)):
            powers = a.unsqueeze(2).pow(offsets[None, None, :, None, None])
            combined = (torch.stack(past[::-1], dim=2)*powers).sum(2)/powers.sum(2)
            state = (1-a)*proposal+a*combined
            output.append(state)
            past = past[1:]+[state]
        return torch.stack(output, dim=2)
    h = h.movedim(2, -1)
    a = gate.movedim(2, -1)
    time = torch.arange(h.shape[-1], device=h.device)
    gap = time[:, None]-time
    log_a = a.log()
    accumulated = log_a.cumsum(-1)
    if mode == "parallel_state":
        # Use the gate at the current query for every older input.
        exponents = log_a.unsqueeze(-1)*gap.clamp_min(0)
        total = exponents.exp()*(1-a.unsqueeze(-1))
        origin = (log_a*(time+1)).exp()
    else:
        exponents = accumulated.unsqueeze(-1)-accumulated.unsqueeze(-2)
        total = exponents.clamp_max(0).exp()*(1-a.unsqueeze(-2))
        origin = accumulated.exp()
    weights = total.masked_fill(gap < 0, 0)
    z = (weights @ h.unsqueeze(-1)).squeeze(-1)
    z = z + origin*seed.unsqueeze(-1)
    return z.movedim(-1, 2)


class RecurrentRotation(nn.Module):
    def __init__(self):
        super().__init__()
        shared = ActualPredictorReadout()
        self.query, self.past, self.join = shared.query, shared.past, shared.join
        self.state = nn.Conv3d(20, 2*CHANNELS, 1)
        self.initialize = nn.Conv2d(12, CHANNELS, 1)
        self.readout = nn.Conv3d(20+CHANNELS, 2, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, item, i, mode):
        base = item.base.fine
        q, s, cadence, v, d1 = base.reading(i, 0, "pooled_free")
        q, s = self.query(q), self.past(s)
        observed = s.unsqueeze(2).expand(-1, -1, q.shape[2], -1, -1)
        hidden = self.join(torch.cat((q, previous_clock(q, cadence), observed), 1))
        incoming, gate = self.state(F.avg_pool3d(hidden, (1, 2, 2))).chunk(2, dim=1)
        seed = self.initialize(F.avg_pool2d(s, 2)).tanh()
        gate = .05+.9*gate.sigmoid()
        latent = causal_summary(incoming.tanh(), gate, seed, mode)
        lifted = F.interpolate(latent, size=hidden.shape[2:], mode="trilinear", align_corners=False)
        local = self.readout(torch.cat((hidden, lifted), dim=1))
        old = item.action[i]
        vector = F.interpolate(local, size=old.shape[2:], mode="trilinear", align_corners=False)
        d2 = base.data.native[i]-base.data.centers[i, 1]
        movement = tangent(vector*expand(energy(old).sqrt()), old, d1, d2)
        action = normalized_fixed(old+movement, old)
        return v+action, action, latent, gate


@torch.inference_mode()
def rollout(model, item, arm):
    indices = torch.arange(len(item), device=item.action.device)
    return torch.cat([model(item, i, arm)[0] for i in indices.split(8)])
