"""Initialize a new patch recurrence from a preceding signed residual trend."""
from dataclasses import dataclass
from typing import Optional

import torch

from .full_residual import draw
from .patch_coefficient_state import RANK, SIZE, patches, project
from .signed_field_recurrence import UNIT
from .source_patch_chart import SourceChart

ARMS = ("rebased", "history", "restart")
LAG = 4


@dataclass
class Context:
    trend: Optional[torch.Tensor] = None
    last: Optional[torch.Tensor] = None


@dataclass
class Boundary:
    anchor: Optional[torch.Tensor]
    trend: Optional[torch.Tensor]
    action: str


class RebasedPatchState(SourceChart):
    """Carry the learned residual difference through the change of reference."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("energy_spatial")
        self.arm = arm

    def prepare(self, prefix):
        return Context()

    def coefficients(self, field):
        n, _, height, width = field.shape
        coordinates = project(self.basis, patches(field/UNIT).flatten(2))
        return coordinates.reshape(n, RANK, height//SIZE, width//SIZE)

    def boundary(self, context, history, raw, t, action=None):
        action = action or self.arm
        if t == 0:
            return Boundary(None, None, "cold")
        slope = (history[:,:, -1]-history[:,:, -1-LAG])/LAG
        anchor = self.coefficients(history[:,:, -1]+slope-raw[:,:,0])
        if action in ("rebased", "reversed", "stale") and context.trend is None:
            raise ValueError("Missing preceding model-issued coefficients")
        if action == "stale":
            return Boundary(context.last, None, "history")
        return Boundary(anchor, context.trend, action)

    def evolve(self, drive, gates, mode):
        if mode.action == "cold":
            return super().evolve(drive, gates, "spatial")
        anchor = mode.anchor
        if mode.action == "rebased":
            anchor = anchor-mode.trend
        elif mode.action == "reversed":
            anchor = anchor+mode.trend
        elif mode.action == "restart":
            anchor = drive[:,0]
        elif mode.action == "cleared":
            anchor = torch.zeros_like(drive[:,0])
        elif mode.action != "history":
            raise ValueError(mode.action)
        # Apply the incoming state once, at the physical boundary. Subsequent
        # state changes and the output complement use the within-window model.
        first = drive[:,0]+gates[:,0]*self.transport(anchor.tanh())
        return super().evolve(torch.cat((first[:,None],drive[:,1:]),1),gates,"spatial")

    def correction(self, context, history, raw, native, t, action=None):
        boundary = self.boundary(context, history, raw, t, action)
        h,b = ((value-native.mean)/native.std for value in (history,raw))
        field,_,coefficients,_ = self.parts(h,b,boundary)
        return UNIT*field,coefficients,boundary

    def issue(self, native, context, history, t):
        raw = draw(native,history)
        correction,a,_ = self.correction(context, history, raw, native, t)
        context.trend = (a[:,-1]-a[:,-1-LAG])/LAG
        context.last = a[:,-1]
        return raw,correction,torch.zeros_like(raw)
