"""Evolve the signed mismatch between a propagated residual and its current estimate."""
import json

import torch

from .patch_coefficient_state import project
from .score_patch_coefficients import as_matrix
from .signed_field_recurrence import SignedField
from .source_patch_chart import SOURCE_ASSET, SourceChart

ARMS = ("tracking_spatial","tracking_independent","tracking_simple","level_spatial","level_independent")
CHANGE_LAG = 4


class TrackingChart(SourceChart):
    def __init__(self, arm):
        if arm not in ARMS or arm=="tracking_simple":
            raise ValueError(arm)
        super().__init__("energy_spatial")
        self.update = arm.split("_")[-1]

    def evolve(self, drive, gates, mode):
        # d_h is the new current estimate, a_h the state. Subtract the prior
        # frame's d before transporting so that carried information is a mismatch
        # in fixed coordinates, with the current estimate acting as an innovation.
        state = drive[:,0]
        coordinates=[state]
        for lead in range(1,drive.size(1)):
            current, previous = drive[:,lead], drive[:,lead-1]
            innovation = current-previous
            if mode=="spatial":
                message = innovation + (state-previous)
            elif mode=="independent":
                message = innovation
            elif mode=="zero":
                message = torch.zeros_like(innovation)
            else:
                raise ValueError(mode)
            state = current + gates[:,lead]*(message+self.transport(message.tanh()))
            coordinates.append(state)
        return torch.stack(coordinates,dim=1)


def build_model(arm):
    return SignedField("simple") if arm=="tracking_simple" else TrackingChart(arm)


class SignedLoss:
    def __init__(self,device="cuda"):
        basis = json.loads(SOURCE_ASSET.read_text())["source_bases"]["physical_residual"]
        self.basis = torch.tensor(basis,device=device,dtype=torch.float32)

    def __call__(self,error):
        coords=project(self.basis,as_matrix(error))
        change=coords[:,CHANGE_LAG:]-coords[:,:-CHANGE_LAG]
        # Divide by all 32 patch coordinates, matching the full physical field units.
        change_mse = change.square().mean()*(4/32)
        return error.square().mean()+3.*change_mse
