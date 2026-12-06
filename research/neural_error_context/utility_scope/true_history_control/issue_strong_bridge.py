"""Issue the fixed ordinary combination and one learned action from observed velocity only."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cadence_data import Context, Issue, UNIT, acquire, unpack
from episode_data import Support, observed_stats
from history_basis import HERE, XOnlyCenter, array_cross, geometry, native_defaults, static_context
from kinematics_data import device, physical
from learn_action import third_axis, tokens
from learn_strong_bridge import ARMS
from score_action import increment, load_head
from direction_data import tiles


class StrongBridgeIssue:
    def __init__(self, arm):
        device()
        native_defaults()
        self.arm = arm
        self.reader, _ = load_head(HERE / "strong_base_learning/all_42", arm)
        self.history = XOnlyCenter()
        self.context = Context()
        self.native = Issue("strong")
        self.support = Support()
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self, x):
        x = x[None] if x.ndim == 4 else x
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        q, features, _, self.denoises = acquire(self.native.native, x)
        assert self.denoises == 4 * len(x)
        norm = self.native.norm
        direct = q + UNIT * unpack(self.native.direct((features - norm["mean"]) / norm["scale"])[0])
        _, refs = self.context(x, q, direct, benchmarks=True)
        centre = tiles(refs["ordinary_logit"])
        hc, h, lib, scale = self.history(x)
        u, v, active = geometry(centre, h, lib)
        third, _ = third_axis(centre, h, lib, (u, v), q if self.arm == "native3" else None)
        axes = (u, v, third * active)
        hu, hv, _ = geometry(hc, h, lib)
        obs = array_cross(observed_stats(x, self.support)["cross"], len(x))
        context = static_context(x, hc, h, lib, obs, (hu, hv), scale)
        local = tokens(x, centre, h, lib, axes, scale, q)
        return physical(centre) + increment(self.reader, context, local, scale, axes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("observed", type=Path)
    p.add_argument("forecast", type=Path)
    args = p.parse_args()
    x = torch.as_tensor(np.load(args.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
    np.save(args.forecast, StrongBridgeIssue(args.arm)(x).cpu().numpy())
