"""A spatial readout with a causal local memory and a matched parallel control."""
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("signed", "magnitude", "misaligned", "no_support", "parallel", "history_query", "zero_native")
COMMON_SCALE = .10


def aggregate(x):
    return F.avg_pool3d(x, (1, 4, 4))


def prepare(x, base, b, history, past, rate, arm):
    recent = x[:, :, -1:]
    common = torch.where(rate[:, None, None, None, None] == 1, x[:, :, 1::2], x[:, :, -10:])
    local_variation = aggregate(common.diff(dim=2).square()).mean(2).add(1e-5).sqrt()
    raw = aggregate(x - recent).flatten(1, 2) / COMMON_SCALE
    packet = aggregate(past).flatten(1, 2) / COMMON_SCALE
    if arm == "magnitude":
        packet = packet.abs()
    elif arm == "misaligned":
        packet = packet.roll((4, 8), dims=(-2, -1))
    elif arm == "no_support":
        packet = torch.zeros_like(packet)
    gap = b - base
    base_step = torch.diff(base, prepend=recent, dim=2)
    native_step = torch.diff(b, prepend=recent, dim=2)
    packed = torch.cat((base - recent, gap, base_step, native_step, history - recent), dim=1)
    signal = (aggregate(packed) / COMMON_SCALE).asinh()
    lead = torch.arange(1, 21, device=x.device, dtype=x.dtype).view(1, 1, 20, 1, 1).expand_as(signal[:, :1]) / 20
    dt = rate.to(x)[:, None, None, None, None].expand_as(lead)
    return raw.asinh(), packet.asinh(), torch.cat((signal, lead, dt), dim=1), local_variation.unsqueeze(2)


def recurrence(initial, content, retention):
    steps = content.size(2)
    horizon = torch.arange(steps, device=content.device)
    causal = horizon[:, None] >= horizon
    logprod = retention.log().cumsum(dim=2)
    ratios = (logprod.unsqueeze(3) - logprod.unsqueeze(2)).clamp_max(0).exp()
    weights = ratios * (1 - retention).unsqueeze(2) * causal[None, None, :, :, None, None]
    states = (weights * content.unsqueeze(2)).sum(dim=3)
    return states + logprod.exp() * initial.unsqueeze(2)


def parallel(initial, content, retention):
    # Every query has the same causal support and conditioning as the recurrent arm.
    keep = F.pad(retention.cumsum(dim=2), (0, 0, 0, 0, 1, 0))
    total = F.pad(((1 - retention) * content).cumsum(dim=2), (0, 0, 0, 0, 1, 0))
    count = torch.arange(1, content.size(2) + 1, device=content.device, dtype=content.dtype)[None, None, :, None, None]
    return (total[:, :, 1:] + initial.unsqueeze(2) * retention) / (count - keep[:, :, 1:] + retention)


class SignedState(nn.Module):
    def __init__(self):
        super().__init__()
        self.observe = nn.Conv2d(40, 16, 3, padding=1)
        self.error = nn.Conv2d(24, 16, 3, padding=1)
        self.initialize = nn.Conv2d(32, 12, 1)
        self.query = nn.Conv3d(12, 16, (1, 3, 3), padding=(0, 1, 1))
        self.encode = nn.Conv3d(28, 24, (1, 3, 3), padding=(0, 1, 1))
        self.decode = nn.Conv3d(28, 16, (1, 3, 3), padding=(0, 1, 1))
        self.output = nn.Conv3d(16, 2, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, obs, error, query, scale, arm):
        h = F.silu(self.observe(obs))
        e = F.silu(self.error(error))
        z = self.initialize(torch.cat((h, e), dim=1)).tanh()
        view = F.silu(self.query(query))
        initial = z.unsqueeze(2).expand(-1, -1, view.size(2), -1, -1)
        inp, gates = self.encode(torch.cat((view, initial), dim=1)).chunk(2, dim=1)
        retain = (gates.sigmoid() * .98 + .01)
        transition = parallel if arm == "parallel" else recurrence
        state = transition(z, inp.tanh(), retain)
        q = self.output(F.silu(self.decode(torch.cat((state, view), dim=1))))
        return F.interpolate(q * scale, size=(20, 32, 64), mode="trilinear", align_corners=True), state
