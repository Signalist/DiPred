"""Form a joint reliability-conditioned correction from one observed window."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cadence_data import Context, Issue, UNIT, acquire, unpack
from differential_data import scale_history
from direction_data import tiles
from episode_data import Support, observed_stats
from fit_joint import load_model
from history_basis import XOnlyCenter, array_cross, geometry, native_defaults, static_context
from joint_data import CENTRES, HERE, MODES, centre_features
from kinematics_data import device, physical
from score_joint import output
from stage_data import packets


class JointIssue:
    def __init__(self, root, arm, centre, seed=42):
        device()
        native_defaults()
        self.arm, self.centre = arm, centre
        self.native = Issue("strong")
        self.context = Context() if centre == "ordinary_logit" else None
        self.history = XOnlyCenter()
        self.support = Support()
        self.readout, _ = load_model(root, seed, arm)
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self, x):
        x = x[None] if x.ndim == 4 else x
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        q, f, _, self.denoises = acquire(self.native.native, x)
        assert self.denoises == 4 * len(x)
        hc, h, library, scale = self.history(x)
        base = hc
        if self.context is not None:
            norm = self.native.norm
            direct = q + UNIT * unpack(self.native.direct((f - norm["mean"]) / norm["scale"])[0])
            _, refs = self.context(x, q, direct, benchmarks=True)
            base = tiles(refs["ordinary_logit"])
        u, v, _ = geometry(hc, h, library)
        cross = array_cross(observed_stats(x, self.support)["cross"], len(x))
        obs_context = static_context(x, hc, h, library, cross, (u, v), scale)
        _, normalizer = scale_history(x)
        packet = packets(f, self.native.native.std, normalizer)
        c, local, cues, axes = centre_features(x, base, h, library, scale, q, packet,
                                               obs_context, CENTRES.index(self.centre))
        _, d = output(self.readout, c, local, cues[self.arm], scale, axes)
        return physical(base) + d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("centre", choices=CENTRES)
    p.add_argument("arm", choices=MODES)
    p.add_argument("observed", type=Path)
    p.add_argument("forecast", type=Path)
    p.add_argument("--output", type=Path, default=HERE / "screen")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    x = torch.as_tensor(np.load(args.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
    result = JointIssue(args.output, args.arm, args.centre, args.seed)(x)
    np.save(args.forecast, result.cpu().numpy())
