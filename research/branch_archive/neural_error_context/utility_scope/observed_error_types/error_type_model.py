"""Learn spatial observation-error coordinates and assess transfer to issued forecasts."""

import torch
from torch import nn
from torch.nn import functional as F


ANCHORS = ("strong_history", "ordinary")
PRETRAINED = ("aligned", "translated", "backcast")
ARMS = (*PRETRAINED, "displaced_support")
PREFIX = 8


def framewise(layer, clip):
    n, c, t, h, w = clip.shape
    out = layer(clip.transpose(1, 2).reshape(n * t, c, h, w))
    return out.unflatten(0, (n, t)).transpose(1, 2)


def lag(clip, context, steps):
    return torch.cat((context[:, :, -steps:], clip), 2)[:, :, :clip.shape[2]]


def damped_backcast(prefix, length):
    lead = torch.arange(1, length + 1, dtype=prefix.dtype, device=prefix.device)[None, None, :, None, None]
    slope = (prefix[:, :, -1:] - prefix[:, :, -5:-4]) / 4
    return prefix[:, :, -1:] + 3 * (1 - (-lead / 3).exp()) * slope


def shear(clip, sign):
    h, w = clip.shape[-2:]
    y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=clip.device),
                          torch.linspace(-1, 1, w, device=clip.device), indexing="ij")
    offset = (3.5 * 2 / (h - 1)) * x * (1 - y.square())
    z = y[None] + sign[:, None, None] * offset
    grid = torch.stack((x.expand_as(z), z), dim=-1)
    n, c, t = clip.shape[:3]
    frames = clip.transpose(1, 2).reshape(n*t, c, h, w)
    warped = F.grid_sample(frames, grid.repeat_interleave(t, 0), padding_mode="border", align_corners=True)
    return warped.unflatten(0, (n, t)).transpose(1, 2)


def contrast_axes(clip, context, sign):
    phase = clip - lag(clip, context, 2)
    attenuated = framewise(lambda v: F.avg_pool2d(v, 5, stride=1, padding=2, count_include_pad=False), clip)
    return phase, attenuated - clip, shear(clip, sign) - clip


def observation_example(x, kind, strength, sign, mode, shift):
    context, clean = x[:, :, :PREFIX], x[:, :, PREFIX:]
    if mode == "backcast":
        return context, clean, damped_backcast(context, clean.shape[2])
    earlier = lag(clean, context, 2)
    later = torch.cat((clean[:, :, 2:], clean[:, :, -1:].expand(-1, -1, 2, -1, -1)), 2)
    phase = torch.where(sign[:, None, None, None, None] > 0, later, earlier) - clean
    attenuation = framewise(lambda v: F.avg_pool2d(v, 5, stride=1, padding=2, count_include_pad=False), clean) - clean
    displacement = shear(clean, sign) - clean
    perturbation = torch.stack((phase, attenuation, displacement), dim=1)[torch.arange(len(x), device=x.device), kind]
    perturbation = perturbation * strength[:, None, None, None, None]
    if mode == "translated":
        perturbation = perturbation.roll(shift, dims=(-2, -1))
    return context, clean, clean + perturbation


def causal(layer, clip, spacing=1):
    return layer(F.pad(clip, (0, 0, 0, 0, 2*spacing, 0)))


class ObservationEncoder(nn.Module):
    def __init__(self, scale, width=8):
        super().__init__()
        self.scale = scale
        self.image = nn.Conv2d(8, width, 5, stride=2, padding=2)
        self.temporal = nn.Conv3d(width, width, (3, 3, 3), padding=(0, 1, 1))
        self.restore = nn.Conv2d(width, 8, 3, padding=1)
        nn.init.zeros_(self.restore.weight)
        nn.init.zeros_(self.restore.bias)

    def encode(self, context, candidate):
        last = context[:, :, -1:]
        v = ((last - context[:, :, -5:-4]) / 4).expand_as(candidate)
        signals = torch.cat((candidate - last, candidate - lag(candidate, context, 1),
                             candidate - lag(candidate, context, 4), v), 1)
        z = F.silu(framewise(self.image, (signals / self.scale).asinh()))
        return z + F.silu(causal(self.temporal, z))

    def forward(self, context, candidate):
        z = self.encode(context, candidate)
        d = framewise(lambda f: F.pixel_shuffle(self.restore(f), 2), z).float() * self.scale
        return candidate + d, z


class ResidualProbe(nn.Module):
    def __init__(self, observer, arm, width=14):
        super().__init__()
        self.observer = observer.requires_grad_(False)
        self.arm = arm
        self.scale = observer.scale
        self.fields = nn.Conv2d(18, width, 5, stride=2, padding=2)
        self.combine = nn.Conv3d(width + 24, width, 1)
        self.short = nn.Conv3d(width, width, 3, padding=(0, 1, 1))
        self.long = nn.Conv3d(width, width, 3, dilation=(2, 1, 1), padding=(0, 1, 1))
        self.decode = nn.Conv2d(width, 8, 3, padding=1)
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)

    @torch.no_grad()
    def observation_context(self, x):
        context, clean = x[:, :, :PREFIX], x[:, :, PREFIX:]
        hindcast = damped_backcast(context, clean.shape[2])
        discrepancy = self.observer.encode(context, clean) - self.observer.encode(context, hindcast)
        if self.arm == "displaced_support":
            discrepancy = discrepancy.roll((4, 8), dims=(-2, -1))
        pooled = torch.cat((discrepancy.mean(2, keepdim=True), discrepancy[:, :, -4:].mean(2, keepdim=True)), 1)
        return pooled, (clean - hindcast).mean(2, keepdim=True)

    def forward(self, x, h, combo, q, anchors=ANCHORS):
        bases = dict(zip(ANCHORS, (h, combo)))
        alternatives = dict(zip(ANCHORS, (combo, h)))
        selected = torch.cat([bases[a] for a in anchors])
        alternate = torch.cat([alternatives[a] for a in anchors])
        native = torch.cat([q] * len(anchors))
        observed = torch.cat([x] * len(anchors))
        s, raw = self.observation_context(x)
        s = torch.cat([s] * len(anchors)).expand(-1, -1, q.shape[2], -1, -1)
        raw = torch.cat([raw] * len(anchors)).expand_as(selected)
        last = observed[:, :, -1:]
        observed_motion = ((last - observed[:, :, -5:-4]) / 4).expand_as(selected)
        horizon = torch.linspace(.05, 1., q.shape[2], device=q.device)[None, None, :, None, None]
        leads = horizon.expand(len(selected), 1, q.shape[2], *q.shape[-2:])
        tag = torch.cat([torch.full_like(leads[:len(x)], ANCHORS.index(a)) for a in anchors])
        terms = (selected - last, native - selected, alternate - selected, selected - lag(selected, observed, 1),
                 selected - lag(selected, observed, 4), native - lag(native, observed, 1), raw, observed_motion)
        channels = torch.cat((*(v.div(self.scale).asinh() for v in terms), leads, tag), dim=1)
        direct = F.silu(framewise(self.fields, channels))
        with torch.no_grad():
            query = self.observer.encode(observed, selected)
        z = F.silu(self.combine(torch.cat((direct, s, query), dim=1)))
        z = z + F.silu(causal(self.short, z))
        z = z + F.silu(causal(self.long, z, spacing=2))
        d = framewise(lambda f: F.pixel_shuffle(self.decode(f), 2), z).float() * self.scale
        return dict(zip(anchors, (selected + d).split(len(q), dim=0))), z
