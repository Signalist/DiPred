"""Compare a source-only residual-energy chart and a blind chart at fixed capacity."""
import json

import torch
from torch import nn

from flow import sha
from .data import ROOT
from .patch_coefficient_state import PatchCoefficients, RANK

ARMS = ("energy_instant","energy_spatial","blind_instant","blind_spatial")
SOURCE_ASSET = ROOT/"results"/"patch_basis_capacity_42_basis.json"


class Innovation(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.linear = head
        self.texture = nn.Conv2d(32,RANK,1,bias=False)
        nn.init.zeros_(self.texture.weight)

    def forward(self, small):
        # Seven hidden channels, each sampled at four fixed subpatch positions.
        subpatch_mean = small.reshape(len(small),7,4,*small.shape[-2:]).mean(1)
        features = torch.cat((small,subpatch_mean),1)
        return self.linear(small) + self.texture(features.tanh())


class SourceChart(PatchCoefficients):
    def __init__(self, arm):
        kind,update = arm.split("_")
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("public_"+update)
        if kind=="energy":
            data = json.loads(SOURCE_ASSET.read_text())
            if len(data["fit_files"]) != 31:
                raise ValueError("Unexpected PCA training cohort")
            frame = torch.tensor(data["source_bases"]["physical_residual"],dtype=self.basis.dtype)
        else:
            # Seeded by the shared trainer. This is the exact chart at initialization
            # of the original public model and costs no additional fitted parameters.
            frame = self.basis.detach().clone()
        del self.basis
        self.register_buffer("basis",frame)
        self.innovation = Innovation(self.innovation)
        self.register_buffer("asset_digest", torch.tensor(list(bytes.fromhex(sha(SOURCE_ASSET))), dtype=torch.uint8))
        assert sum(p.numel() for p in self.parameters())==3039
