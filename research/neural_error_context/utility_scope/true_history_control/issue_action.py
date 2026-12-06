"""Run a learned signed correction on one physical twenty-frame history."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cadence_data import Native, acquire
from episode_data import Support, observed_stats
from history_basis import XOnlyCenter, array_cross, geometry, native_defaults, static_context
from kinematics_data import device, physical
from learn_action import ARMS, third_axis, tokens
from score_action import increment, load_head


class ActionIssue:
    def __init__(self, fit, arm):
        device()
        native_defaults()
        self.arm = arm
        self.readout, _ = load_head(fit, arm)
        self.history = XOnlyCenter()
        self.backbone = None if arm == "history3" else Native()
        self.support = Support()
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self, x):
        x = x[None] if x.ndim == 4 else x
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        centre, h, lib, scale = self.history(x)
        u, v, active = geometry(centre, h, lib)
        cross = array_cross(observed_stats(x, self.support)["cross"], len(x))
        context = static_context(x, centre, h, lib, cross, (u, v), scale)
        query = None
        self.denoises = 0
        if self.backbone is not None:
            query, _, _, self.denoises = acquire(self.backbone, x)
            assert self.denoises == 4 * len(x)
        third, _ = third_axis(centre, h, lib, (u, v), query if self.arm == "native3" else None)
        axes = (u, v, third * active)
        local = tokens(x, centre, h, lib, axes, scale, query)
        return physical(centre) + increment(self.readout, context, local, scale, axes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("observed", type=Path)
    p.add_argument("forecast", type=Path)
    args = p.parse_args()
    x = torch.as_tensor(np.load(args.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
    result = ActionIssue(args.fit, args.arm)(x)
    np.save(args.forecast, result.cpu().numpy())
