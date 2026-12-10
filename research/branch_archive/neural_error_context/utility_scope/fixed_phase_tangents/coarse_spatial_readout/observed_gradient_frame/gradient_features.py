"""Legal spatial velocity coordinates and matched observed-support controls."""

import torch
from torch.nn import functional as F

from fresh_state import CUTS
from hidden_resolution import block_mean, permute_tiles

ARMS = {
    "gradient_signed": ("gradient", "signed"),
    "gradient_unsigned": ("gradient", "unsigned"),
    "gradient_rolled": ("gradient", "rolled"),
    "gradient_motion": ("gradient", "motion"),
    "cartesian_signed": ("cartesian", "signed"),
    "cartesian_unsigned": ("cartesian", "unsigned"),
}
DIMS = (1, 3, 4)


def pool2(x):
    return F.avg_pool3d(x, (1, 2, 2))


def detail(x):
    z = pool2(x)
    return z - block_mean(z)


def axes(x):
    v = pool2(x[:, :, -4:].mean(2, keepdim=True))
    p = F.pad(v.squeeze(2), (1, 1, 1, 1), mode="replicate")
    dx = (p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2]).unsqueeze(2) / 4
    dy = (p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1]).unsqueeze(2) / 4
    direction = dx * v[:, :1] + dy * v[:, 1:2]
    norm = direction.square().sum(1, keepdim=True).sqrt()
    east = torch.zeros_like(direction)
    east[:, 0] = 1
    unit = torch.where(norm > 1e-7, direction / norm.clamp_min(1e-7), east)
    return unit, east, norm.le(1e-7)


def project(x, axis):
    a, b = axis.split(1, dim=1)
    u, v = x.split(1, dim=1)
    return torch.cat((a*u + b*v, -b*u + a*v), 1)


def restore(x, axis):
    a, b = axis.split(1, dim=1)
    return project(x, torch.cat((a, -b), 1))


def energy_match(x, ref):
    target = ref.square().mean(DIMS, keepdim=True).sqrt()
    before = x.square().mean(DIMS, keepdim=True).sqrt()
    return x * (target / before.clamp_min(1e-10))


def physical_inputs(fields, aux):
    x, b, h, anchor = (fields[k].cuda() for k in ("x", "b", "h", "hidden"))
    recent = x[:, :, -4:].mean(2, keepdim=True)
    earlier = x[:, :, -8:-4].mean(2, keepdim=True)
    physical = (recent, recent - earlier, anchor - recent, b - anchor,
                h - anchor, aux["whole"].cuda() - anchor)
    base = tuple(detail(v) for v in physical)
    short = aux["short"].cuda()
    signed = tuple(detail((x[:, :, cut:cut+4] - short[:, i]).mean(2, keepdim=True))
                   for i, cut in enumerate(CUTS))
    motion = tuple(detail((x[:, :, cut:cut+4] - x[:, :, cut-1:cut]).mean(2, keepdim=True))
                   for cut in CUTS)
    flow, east, degenerate = axes(x)
    rate = x.new_tensor([row["rate"] for row in fields["rows"]])
    time = (rate[:, None] * torch.arange(1, 21, device=x.device)[None, :] / 40)[:, None, :, None, None]
    return anchor, (flow, east), torch.cat((torch.ones_like(time), time, time.square()), 1), base, signed, motion, degenerate


def make_features(packet, arm):
    anchor, frame, time, raw, errors, observed_motion, _ = packet
    coordinate, support = ARMS[arm]
    axis = frame[coordinate == "cartesian"]
    base = [project(v, axis) for v in raw]
    signed = [project(v, axis) for v in errors]
    if support == "unsigned":
        extras = [torch.zeros_like(v) for v in signed]
    elif support == "rolled":
        extras = [permute_tiles(v) for v in signed]
    elif support == "motion":
        extras = [energy_match(project(v, axis), ref) for v, ref in zip(observed_motion, signed)]
    else:
        extras = signed
    if support in ("rolled", "motion"):
        for v, ref in zip(extras, signed):
            torch.testing.assert_close(v.square().mean(DIMS), ref.square().mean(DIMS), atol=1e-10, rtol=2e-5)
    vectors = [*base, *(v.abs() for v in signed), *extras]
    shape = anchor[:, :1, :, ::2, ::2].shape
    within_observation = torch.cat([v.expand(-1, -1, *shape[2:]) for v in vectors], 1)
    # Scale the constant and time columns to the physical magnitudes of velocity detail.
    within_observation = torch.cat((torch.full_like(within_observation[:, :1], .025), within_observation), 1)
    design = (time[:, :, None] * within_observation[:, None]).flatten(1, 2)
    return design, axis
