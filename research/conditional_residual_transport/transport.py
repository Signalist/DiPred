"""Conditional flow matching on whole residual trajectories in frozen scale units."""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent


class ResidualVelocity(nn.Module):
    def __init__(self):
        super().__init__()
        width = 48
        self.condition = nn.Sequential(nn.Conv2d(162, width, 1), nn.SiLU(),
                                       nn.Conv2d(width, width, 3, padding=1))
        self.state = nn.Conv2d(40, width, 3, padding=1)
        self.time = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width))
        self.local = nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
        self.coarse = nn.Sequential(nn.AvgPool2d(4), nn.Conv2d(width, width, 3, padding=1),
                                    nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))
        self.out = nn.Conv2d(width, 40, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def encode(self, z, scale):
        return self.condition(torch.cat((z, (scale / .02).log().flatten(1, 2)), 1))

    def adjustment(self, xt, t, context):
        frequency = math.pi * t
        phase = torch.stack((t, frequency.cos(), frequency.sin(),
                             (2 * frequency).cos(), (2 * frequency).sin()), dim=1)
        h = self.state(xt.flatten(1, 2)) + self.time(phase)[:, :, None, None] + context
        local = self.local(h)
        coarse = F.interpolate(self.coarse(local), size=h.shape[-2:], mode='bilinear', align_corners=False)
        return self.out(F.silu(h + coarse) + local).reshape_as(xt)

    def forward(self, xt, t, context):
        time = t[:, None, None, None, None]
        variance = time.square() + (1 - time).square()
        return self.adjustment(xt, t, context) + (2 * time - 1) / variance * xt


def load_flow(arm, checkpoint='best', device='cuda'):
    if arm not in ('white', 'correlated') or checkpoint not in ('best', 'last'):
        raise ValueError((arm, checkpoint))
    payload = torch.load(ROOT / f'flow_{arm}_{checkpoint}.pt', map_location=device)
    net = ResidualVelocity().to(device)
    net.load_state_dict(payload['weights'])
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def draw(net, z, s, e0, steps=4):
    """Return physical residual samples [members,windows,2,20,32,64]."""
    if steps < 1 or e0.shape[1:] != s.shape or len(s) != len(z):
        raise ValueError('Check number of evaluations and tensor shapes')
    context = net.encode(z, s)
    output = []
    for group in e0.split(max(1, 32 // len(s))):
        # x_t = q(t)*h_t, q(t)^2=t^2+(1-t)^2. Integrate h_t so zero learned
        # adjustment exactly preserves the prior for any evaluation budget.
        h = (group / s).flatten(0, 1)
        enc = context.repeat(len(group), 1, 1, 1)
        for index in range(steps):
            midpoint = (index + .5) / steps
            q = math.sqrt(midpoint ** 2 + (1 - midpoint) ** 2)
            t = h.new_full((len(h),), midpoint)
            h = h + net.adjustment(h * q, t, enc) / (q * steps)
        output.append(h.reshape_as(group) * s)
    return torch.cat(output)
