"""A genuinely supervised auxiliary forecaster for valid nested history prefixes."""

import torch
from torch import nn
from torch.nn import functional as F

PREFIXES = (8, 12, 16, 20)


class PrefixForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Conv2d(12, 26, 3, padding=1)
        self.mix = nn.Conv2d(26, 26, 3, padding=1)
        self.velocity = nn.Conv2d(26, 40, 1)
        nn.init.zeros_(self.velocity.weight)
        nn.init.zeros_(self.velocity.bias)

    def forward(self, x):
        if x.size(2) not in PREFIXES:
            raise ValueError("expected a registered 8, 12, 16 or 20-frame prefix")
        last = x[:, :, -1]
        mean = x.mean(2)
        scale = (x - mean.unsqueeze(2)).square().mean((1, 2, 3, 4)).sqrt().clamp_min(2e-4).reshape(-1, 1, 1, 1)
        change1 = last-x[:, :, -2]
        recent = x[:, :, -4:].mean(2)
        earlier = x[:, :, -8:-4].mean(2)
        spread = x.var(dim=2, correction=0).clamp_min(0.).sqrt()
        pack = torch.cat((last, last-mean, last-recent, recent-earlier, change1, spread), dim=1)
        f = F.silu(self.encode((pack/scale).asinh()))
        f = f + F.silu(self.mix(f))
        d = self.velocity(f).unflatten(1, (2, 20)) * scale.unsqueeze(2)
        return last.unsqueeze(2)+d
