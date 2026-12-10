"""Pool the forecast-tangent projection before bounding the signed correction."""

from dataclasses import dataclass

import torch

from audit_direction import time_derivative
from audit_phase_coherence import moments, pool, update
from density_model import CoverageModel
from intersection import orthogonal, patches

ARMS = ("coarse_phase", "fine_phase", "coarse_rotated", "coarse_direct")


@dataclass
class PhaseReadoutInputs:
    base: object
    phase: torch.Tensor
    rotated: torch.Tensor

    @property
    def anchor(self):
        return self.base.anchor

    @property
    def axes(self):
        return self.base.axes

    def __len__(self):
        return len(self.base)


@torch.no_grad()
def prepare(base):
    phase, rotated = [], []
    for ids in torch.arange(len(base),device=base.anchor.device).split(16):
        axes = base.axes[ids]
        tangent = orthogonal(patches(time_derivative(base.anchor[ids])).double(), axes)
        norm = tangent.norm(dim=-1, keepdim=True)
        direction = tangent / norm.clamp_min(1e-12)
        a, b = tangent.chunk(2, dim=-1)
        spin = orthogonal(torch.cat((-b, a), dim=-1), axes)
        spin = spin - (spin * direction).sum(-1, keepdim=True) * direction
        length = spin.norm(dim=-1, keepdim=True)
        spin = torch.where(length > 1e-12, spin / length.clamp_min(1e-12) * norm, tangent)
        torch.testing.assert_close(spin.norm(dim=-1, keepdim=True), norm, rtol=2e-7, atol=1e-11)
        phase.append(tangent)
        rotated.append(spin)
    return PhaseReadoutInputs(base,torch.cat(phase),torch.cat(rotated))


class PhaseReadout(CoverageModel):
    def forward(self, data, ids, arm):
        context = "direct" if arm == "coarse_direct" else "paired_error"
        _, velocity, state = super().forward(data.base, ids, context)
        source = data.rotated if arm == "coarse_rotated" else data.phase
        direction = source[ids]
        point = data.anchor[ids]
        t, s = (1,4) if arm == "fine_phase" else (5,16)
        pooled, block = pool(moments(patches(velocity).double(), direction, *point.shape[-2:]),t,s)
        inner, power = pooled.unbind(1)
        coefficient = .5*(2*inner/power.clamp_min(1e-12)).tanh()
        corrected = update(point,direction,coefficient,block)
        return corrected, corrected-point, state
