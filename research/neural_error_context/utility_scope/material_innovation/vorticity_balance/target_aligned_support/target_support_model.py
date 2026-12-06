"""Local support gradients as features for the true deployment residual."""

import torch
from torch import nn

from build_issue import CUTS
from hindcast_model import ResidualHead
from prefix_model import BASIS, target_suffix
from sequence_model import UNIT, low
from train_span import SpanHead

ARMS = ("raw", "absolute", "mispaired", "signed")


def support_states(prefix, x, rates, arms=ARMS):
    x = low(x)
    point, design = prefix.issue(x, rates)
    target = target_suffix(x)
    strength = design.square().mean((1, 4, 5), keepdim=True).clamp_min(0.01).sqrt()
    unit_design = design / strength
    out = {}
    if "raw" in arms:
        before = torch.stack([x[:, :, cut-1] for cut in CUTS], dim=1).repeat_interleave(4, dim=1)
        out["raw"] = unit_design * ((target - before) / UNIT).unsqueeze(3)
    if any(arm != "raw" for arm in arms):
        signed = unit_design * ((target - point) / UNIT).unsqueeze(3)
        if "signed" in arms:
            out["signed"] = signed
        if "absolute" in arms:
            out["absolute"] = signed.abs()
        if "mispaired" in arms:
            wrong = signed.unflatten(1, (-1, 4)).roll(2, dims=2).flatten(1, 2).roll(11, dims=-1)
            norm = signed.norm(dim=3, keepdim=True)
            shifted_norm = wrong.norm(dim=3, keepdim=True)
            out["mispaired"] = torch.where(shifted_norm > 1e-12, wrong * (norm / shifted_norm.clamp_min(1e-12)), -signed)
    return {arm: value.asinh().flatten(2, 3).contiguous() for arm, value in out.items()}


class SupportHead(SpanHead):
    def __init__(self, width=12):
        ResidualHead.__init__(self, width)
        self.query[0] = nn.Conv2d(26, width, 3, padding=1)
        self.encoder[0] = nn.Conv2d(16 + 2*BASIS, width, 3, padding=1)

    def forward(self, current, tokens, frozen, direction):
        return super().forward(current, tokens, frozen, direction, "observed")
