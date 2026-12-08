"""Matched probes for direction information in the original terminal activation."""

import torch
from torch import nn
from torch.nn import functional as F

from actual_transfer_model import ActualPredictorReadout
from episode_model import UNIT
from residual_coordinates import previous_clock
from state_model import lift, project_state

ARMS = ("terminal_aligned", "terminal_mispaired", "terminal_physical")


@torch.no_grad()
def choices(clean, hidden, donors):
    terminal = hidden[:, :, -1].float()
    physical = F.interpolate(clean[:, -1].float(), size=(16, 8, 16), mode="trilinear",
                             align_corners=False).flatten(1, 2)
    field = terminal.square().mean(1, keepdim=True).sqrt()

    def match_energy(x):
        result = x*(field/x.square().mean(1, keepdim=True).clamp_min(1e-10).sqrt())
        torch.testing.assert_close(result.square().mean(1, keepdim=True), field.square(), atol=3e-7, rtol=1e-5)
        return result

    return terminal, match_energy(terminal[donors]), match_energy(physical)


class TerminalState(nn.Module):
    def __init__(self):
        super().__init__()
        shared = ActualPredictorReadout()
        self.query, self.past, self.join = shared.query, shared.past, shared.join
        self.extra = nn.Sequential(nn.Conv2d(32, 12, 1), nn.SiLU())
        self.mixer = nn.Sequential(nn.Conv3d(32, 16, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU(),
                                   nn.Conv3d(16, 2, 1))
        nn.init.zeros_(self.mixer[-1].weight)
        nn.init.zeros_(self.mixer[-1].bias)

    def forward(self, item, i, field):
        q, s, dt, v, _ = item.base.fine.reading(i, 0, "pooled_free")
        q = self.query(q)
        s = self.past(s).unsqueeze(2).expand(-1, -1, q.shape[2], -1, -1)
        x = self.join(torch.cat((q, previous_clock(q, dt), s), dim=1))
        feature = self.extra(field[i])
        feature = F.interpolate(feature, size=x.shape[-2:], mode="bilinear", align_corners=False)
        feature = feature.unsqueeze(2).expand(-1, -1, q.shape[2], -1, -1)
        velocity = self.mixer(torch.cat((x, feature), dim=1))
        return project_state(item, i, UNIT*lift(velocity, v))


@torch.inference_mode()
def infer(model, item, field):
    ids = torch.arange(len(item), device=field.device)
    return torch.cat([model(item, i, field) for i in ids.split(8)])
