"""Causal direct and retained residual readouts with identical learned parameters."""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SIGNED = HERE.parent / "signed_transfer"
sys.path.insert(0, str(SIGNED))
from signed_net import Innovation

BASE_ARMS = ("state_direct", "state_carry", "history_direct", "history_carry")
FIXED_ARMS = ("state_fixed", "history_fixed")
ARMS = BASE_ARMS + FIXED_ARMS
ATTRIBUTION_ARMS = ("magnitude_direct", "magnitude_carry")
DIRECTION = {arm: 1 for arm in ARMS if arm.startswith("history_")}


def state_inputs(data, ids, arm):
    direction = DIRECTION.get(arm, 0)
    selected = [data[name][ids, direction].float() for name in ("mag", "odd", "u")]
    return (*selected, data["unit"][ids])


class ResidualState(Innovation):
    def __init__(self, inputs, arm):
        if arm not in ARMS + ATTRIBUTION_ARMS:
            raise ValueError(arm)
        super().__init__(inputs, "free")
        self.arm = arm
        self.temporal_mode = "fit"
        self.features[2].padding = (0, 0, 0)
        self.gate = nn.Conv3d(28, 1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, base, odd, direction, scale, sign=None, details=False, return_state=False):
        if sign is not None:
            raise ValueError("Residual-state heads take physical input features")
        if self.arm.startswith("magnitude_"):
            odd, direction = odd.abs(), direction.abs()
        inputs = torch.cat((base, odd, direction.asinh()), -1).movedim(-1, 1).contiguous()
        early = self.features[:2](inputs)
        latent = self.features[2:](F.pad(early, (0, 0, 0, 0, 2, 0)))
        raw = self.final(latent).movedim(1, -1)
        gate = self.gate(latent).movedim(1, -1).sigmoid()
        if self.arm.endswith("_fixed"):
            raw = raw * (2 * gate)
            gate = torch.full_like(gate, .5)
        norm = (raw.square().mean(-1, keepdim=True) + 1e-10).sqrt()
        proposal = raw * (2 * (norm / 2).tanh() / norm)
        if self.temporal_mode == "fixed_gate":
            gate = torch.full_like(gate, .5)
        if self.arm.endswith(("_carry", "_fixed")) and self.temporal_mode != "reset":
            emitted = []
            state = torch.zeros_like(proposal[:, 0])
            for update, admit in zip(proposal.unbind(dim=1), gate.unbind(dim=1)):
                state = torch.lerp(state, update, admit)
                emitted.append(state)
            residual = torch.stack(emitted, dim=1)
        else:
            residual = gate * proposal
        result = residual * scale[..., None]
        if return_state:
            return result, gate, proposal * scale[..., None]
        return (result, latent) if details else result
