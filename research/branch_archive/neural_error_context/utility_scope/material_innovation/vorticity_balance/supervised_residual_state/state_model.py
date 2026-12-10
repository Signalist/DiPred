"""Predict a physically defined residual state and use it in a learned correction."""

import torch
from torch import nn
from torch.nn import functional as F

from actual_transfer_model import ActualPredictorReadout
from dictionary_head import energy, expand, normalized_fixed, tangent
from episode_model import UNIT
from residual_coordinates import previous_clock

ARMS = ("lag_supervised", "current_supervised", "lag_points_only", "lag_shifted_labels")


def lift(x, other):
    return F.interpolate(x, size=other.shape[2:], mode="trilinear", align_corners=False)


def project_state(item, i, velocity):
    data = item.base.fine.data
    return tangent(velocity, item.action[i], data.direction[i], data.native[i]-data.centers[i, 1])


def issued(item, i):
    return item.base.fine.data.centers[i, 0]+item.action[i]


class SupervisedState(nn.Module):
    def __init__(self):
        super().__init__()
        shared = ActualPredictorReadout()
        self.query, self.past, self.join = shared.query, shared.past, shared.join
        self.state = nn.Conv3d(20, 2, 1)
        self.prior = nn.Conv2d(12, 2, 1)
        self.decode = nn.Sequential(nn.Conv3d(22, 16, (1, 3, 3), padding=(0, 1, 1)),
                                    nn.SiLU(), nn.Conv3d(16, 2, 1))
        nn.init.zeros_(self.state.weight)
        nn.init.zeros_(self.state.bias)
        nn.init.zeros_(self.prior.weight)
        nn.init.zeros_(self.prior.bias)
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, item, i, arm):
        query, context, dt, base, _ = item.base.fine.reading(i, 0, "pooled_free")
        query, context = self.query(query), self.past(context)
        s = context.unsqueeze(2).expand(-1, -1, query.shape[2], -1, -1)
        hidden = self.join(torch.cat((query, previous_clock(query, dt), s), dim=1))
        old = item.action[i]
        initial = self.prior(context).unsqueeze(2)
        native_state = self.state(hidden)
        physical_state = project_state(item, i, UNIT*lift(native_state, old))
        previous = torch.cat((initial, F.avg_pool3d(physical_state, (1, 2, 2))[:, :, :-1]/UNIT), dim=2)
        current = F.avg_pool3d(physical_state, (1, 2, 2))/UNIT
        # Both controls use the same legal first-frame input and learn its effect.
        if arm == "current_supervised":
            previous = torch.cat((initial, current[:, :, 1:]), dim=2)
        local = self.decode(torch.cat((hidden, previous), dim=1))
        rotation = project_state(item, i, lift(local, old)*expand(energy(old).sqrt()))
        action = normalized_fixed(old+rotation, old)
        return base+action, physical_state, action, previous


@torch.inference_mode()
def predict(net, item, arm):
    pairs = [net(item, i, arm)[:3] for i in torch.arange(len(item), device=item.action.device).split(8)]
    return tuple(torch.cat(fields) for fields in zip(*pairs))
