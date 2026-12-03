"""Single-window SimpleRes and a learned two-coordinate tangent readout."""
import torch
from torch import nn
from torch.nn import functional as F
from research.corrector_simple_baseline.model import SimpleCorrector


class Corrector(nn.Module):
    def __init__(self, kind, mean, std, tile=(4,4,4), unit=0.02):
        super().__init__()
        self.kind, self.tile, self.unit = kind, tuple(tile), unit
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.encoder = SimpleCorrector()
        if kind == "Wide":
            self.encoder.net = nn.Sequential(nn.Conv3d(4,13,3,padding=1),nn.SiLU(),
                                             nn.Conv3d(13,14,3,padding=1),nn.SiLU(),
                                             nn.Conv3d(14,2,3,padding=1))
            nn.init.zeros_(self.encoder.net[-1].weight)
            nn.init.zeros_(self.encoder.net[-1].bias)
        elif kind not in ("SimpleRes","Tangent","Shifted"):
            raise ValueError(kind)

    def readout(self, h, b):
        raw = self.encoder((h-self.mean)/self.std, (b-self.mean)/self.std)
        if self.kind in ("Tangent","Shifted"):
            return F.avg_pool3d(raw, self.tile)
        return raw

    def decode(self, state, b):
        if self.kind in ("SimpleRes","Wide"):
            return self.unit * state
        dy, dx = torch.gradient(b, dim=(-2,-1))
        if self.kind == "Shifted":
            dy, dx = [v.roll(b.shape[-1]//2, dims=-1) for v in (dy,dx)]
        coeff = F.interpolate(state, size=b.shape[-3:], mode="nearest")
        return coeff[:,:1]*dy + coeff[:,1:]*dx

    def forward(self, h, b):
        return self.decode(self.readout(h,b), b)
