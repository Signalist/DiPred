"""A local neural residual with a matched differential or direct decoder."""
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("potential", "direct", "unsigned", "shifted", "history")


def derivative(field, axis):
    """Index-grid first difference with one-sided edges and no wraparound."""
    a = field.movedim(axis, -1)
    front = a[..., 1:2] - a[..., :1]
    inside = .5 * (a[..., 2:] - a[..., :-2])
    back = a[..., -1:] - a[..., -2:-1]
    return torch.cat((front, inside, back), -1).movedim(-1, axis)


def kinematics(field, channel=1):
    u, v = field.unbind(channel)
    curl = derivative(v, -1) - derivative(u, -2)
    div = derivative(u, -1) + derivative(v, -2)
    return torch.stack((curl, div), channel)


def from_potential(raw, details=False):
    psi, phi = raw.unbind(1)
    rotation = torch.stack((derivative(psi, -2), -derivative(psi, -1)), 1)
    gradient = torch.stack((derivative(phi, -1), derivative(phi, -2)), 1)
    return (rotation, gradient) if details else rotation + gradient


class ObservedMemory(nn.Module):
    """Consume observed errors in cutoff order, with a shared proxy encoder."""
    def __init__(self, width):
        super().__init__()
        self.proxy = nn.Sequential(nn.Conv2d(12, width, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
        self.transition = nn.Conv2d(2 * width, 2 * width, 3, padding=1)
        self.width = width

    def forward(self, support):
        n, cut, proxy, _, height, width = support.shape
        features = self.proxy(support.flatten(0, 2)).reshape(n, cut, proxy, self.width, height, width).mean(2)
        state = torch.zeros_like(features[:, 0])
        for f in features.unbind(1):
            gate, proposal = self.transition(torch.cat((f, state), 1)).chunk(2, 1)
            state = torch.lerp(state, proposal.tanh(), gate.sigmoid())
        return state


class DefectField(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.history = nn.Sequential(nn.Conv2d(45, 20, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(20, 16, 3, padding=1), nn.SiLU())
        self.memory = ObservedMemory(16)
        self.frame = nn.Sequential(nn.Conv2d(39, 20, 1), nn.SiLU(),
                                   nn.Conv2d(20, 16, 3, padding=1), nn.SiLU())
        self.causal = nn.Sequential(nn.Conv3d(32, 32, (3, 1, 1), groups=32), nn.SiLU(),
                                    nn.Conv3d(32, 16, 1), nn.SiLU())
        self.output = nn.Sequential(nn.Conv2d(64, 32, 1), nn.SiLU(),
                                    nn.Conv2d(32, 24, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(24, 4, 1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, hist, support, issue, center, scale, details=False):
        n, leads, _, height, width = issue.shape
        if self.arm in ("unsigned", "shifted"):
            key, error = support.split(6, dim=3)
            error = error.abs() if self.arm == "unsigned" else error.roll((8, 16), dims=(-2, -1))
            support = torch.cat((key, error), 3)
        context = self.history(hist)
        memory = self.memory(support)
        instant = self.frame(issue.flatten(0,1)).reshape(n, leads, 16, height, width)
        across = torch.cat((instant.transpose(1,2), memory[:, :, None].expand(-1, -1, leads, -1, -1)), 1)
        temporal = self.causal(F.pad(across, (0,0,0,0,2,0))).transpose(1,2)
        constant = torch.cat((context, memory), 1)[:, None].expand(-1, leads, -1, -1, -1)
        raw = self.output(torch.cat((constant, instant, temporal), 2).flatten(0,1)).float()
        coarse = F.interpolate(F.avg_pool2d(raw[:, :2], 8), (height, width), mode="bilinear", align_corners=False)
        local = raw[:, 2:] if self.arm == "direct" else from_potential(raw[:, 2:])
        reshape = lambda p: p.reshape(n, leads, 2, height, width).transpose(1,2)
        c, d = scale * reshape(coarse), scale * reshape(local)
        pred = center + c + d
        if details:
            return pred, c, d, memory
        return pred
