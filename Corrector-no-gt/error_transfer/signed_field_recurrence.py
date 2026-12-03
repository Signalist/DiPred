"""Generate the signed velocity residual by recurring directly over physical frames."""
import torch
from torch import nn
from torch.nn import functional as F

from research.corrector_simple_baseline.model import network
from .full_residual import draw

ARMS = ("simple", "spatial", "point", "instant")
UNIT = 0.02


class SignedField(nn.Module):
    """The complete two-channel output is the state, in fixed physical units."""
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.head = network("cpu")
        if arm != "simple":
            # Reassign 36 of the final 3D convolution's weights to the state kernel.
            # The other 396 weights and the two biases drive new frame residuals.
            output = self.head.net[-1]
            self.current = nn.Parameter(output.weight[:, :6].detach().clone())
            self.outer = nn.Parameter(output.weight[:, 6:, [0, 2]].detach().clone())
            self.bias = nn.Parameter(output.bias.detach().clone())
            self.transition = nn.Parameter(torch.empty(2, 2, 3, 3))
            nn.init.normal_(self.transition, std=0.025)
            del self.head.net[-1]
        assert sum(p.numel() for p in self.parameters()) == 3042

    def drivers(self, history, raw):
        inputs = torch.cat((history, raw), 1).contiguous(memory_format=torch.channels_last_3d)
        hidden = self.head.net(inputs)
        gap = self.outer.new_zeros(2, 2, 1, 3, 3)
        side = torch.cat((self.outer[:, :, :1], gap, self.outer[:, :, 1:]), 2)
        weight = torch.cat((self.current, side), 1)
        drive = F.conv3d(hidden, weight, self.bias, padding=1)
        gate = hidden[:, :2].sigmoid()
        return drive, gate

    def evolution(self, drive, gate, mode=None, pulse=None):
        mode = mode or self.arm
        n, _, steps, height, width = drive.shape
        if mode not in ("spatial", "point", "instant"):
            raise ValueError(mode)
        if mode != "spatial":
            center = self.transition[:, :, 1:2, 1:2]
            condition = drive.transpose(1, 2).reshape(-1, 2, height, width).tanh()
            weights = self.transition
            if mode == "point":
                weights = weights - F.pad(center, (1, 1, 1, 1))
            innovation_message = F.conv2d(condition, weights, padding=1).reshape(n, steps, 2, height, width)
        state = drive[:, :, 0]
        if pulse is not None:
            state = state + pulse
        outputs = [state]
        for t in range(1, steps):
            if mode == "spatial":
                message = state + F.conv2d(state.tanh(), self.transition, padding=1)
            elif mode == "point":
                message = state + F.conv2d(state.tanh(), center) + innovation_message[:, t]
            else:
                message = drive[:, :, t] + innovation_message[:, t]
            state = drive[:, :, t] + gate[:, :, t] * message
            outputs.append(state)
        return torch.stack(outputs, 2)

    def issue(self, native, context, history, t, mode=None):
        raw = draw(native, history)
        h, b = ((v-native.mean)/native.std for v in (history, raw))
        if self.arm == "simple":
            correction = self.head(h, b)
        else:
            correction = self.evolution(*self.drivers(h, b), mode=mode)
        return raw, UNIT * correction, torch.zeros_like(raw)

    def prepare(self, prefix):
        return None
