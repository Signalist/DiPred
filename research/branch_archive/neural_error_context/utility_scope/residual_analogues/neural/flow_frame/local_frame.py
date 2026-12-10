"""Represent velocity components in a rotation derived from the observed window."""

import torch
from torch.nn import functional as F

from learned_basis import field_from, tiles
from measured_attention import available

ARMS = {
    "fixed_signed": ("fixed", "signed_native"),
    "flow_signed": ("flow", "signed_native"),
    "strain_signed": ("strain", "signed_native"),
    "misplaced_strain": ("misplaced", "signed_native"),
    "strain_motion": ("strain", "motion_native"),
    "strain_history_query": ("strain", "signed_history"),
    "strain_parallel": ("strain", "signed_parallel"),
}


def gradient(v):
    dx = (torch.cat((v[..., 1:], v[..., -1:]), -1) - torch.cat((v[..., :1], v[..., :-1]), -1)) * .5
    dy = (torch.cat((v[..., 1:, :], v[..., -1:, :]), -2) - torch.cat((v[..., :1, :], v[..., :-1, :]), -2)) * .5
    return dx, dy


def bases(x):
    avg = x[:, :, -8:].mean(dim=2)
    local = F.avg_pool2d(avg, (8, 16)).permute(0, 2, 3, 1).contiguous()
    one = torch.ones_like(local[..., 0])
    fixed = torch.stack((one, torch.zeros_like(one)), dim=-1)
    speed = torch.linalg.vector_norm(local, dim=-1, keepdim=True)
    flow = torch.where(speed > 5e-5, local / speed.clamp_min(5e-5), fixed)
    dx, dy = gradient(avg)
    stretch = F.avg_pool2d(torch.stack((dx[:, 0] - dy[:, 1], dy[:, 0] + dx[:, 1]), dim=1), (8, 16))
    along, across = stretch.unbind(dim=1)
    angle = .5 * torch.atan2(across, along)
    strain = torch.stack((angle.cos(), angle.sin()), dim=-1)
    orientation = (strain * flow).sum(dim=-1, keepdim=True)
    strain = torch.where(orientation < 0, -strain, strain)
    informative = (along.square() + across.square() > 1e-14).unsqueeze(-1)
    strain = torch.where(informative, strain, flow)
    return dict(fixed=fixed, flow=flow, strain=strain, misplaced=strain.roll((1, 1), dims=(1, 2)))


def transform(x, axis, inverse=False):
    a, b = (v[..., None, None, None] for v in axis.unbind(-1))
    if inverse:
        b = -b
    u, v = tiles(x).unbind(3)
    return field_from(torch.stack((a * u + b * v, -b * u + a * v), dim=3))


def prepare(bank, arms=ARMS):
    basis = bases(bank["x"])
    features = {}
    for arm in arms:
        frame, style = ARMS[arm]
        axis = basis[frame]
        if frame not in features:
            fields = {k: bank[k] for k in ("x", "support", "strong_state_history", "native", "empirical")}
            if frame != "fixed":
                fields = {k: transform(v, axis) for k, v in fields.items()}
            features[frame] = fields
        yield arm, (axis, available(features[frame], style))


def forward(model, arm, axis, features):
    d, state, attention = model(*features, ARMS[arm][1])
    if ARMS[arm][0] != "fixed":
        d = transform(d, axis, inverse=True)
    return d, state, attention
