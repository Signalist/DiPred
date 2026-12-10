"""Single-trajectory DiPred forecast with a learned vorticity-phase readout."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cadence_data import AMP, Context, Issue, UNIT, acquire, unpack
from causal_state import state_inputs
from direction_data import features_from, physical, tiles
from episode_data import Support, observed_stats
from fit_vorticity import SCOPES, coefficients
from kinematics_data import device
from phase_data import project_state
from readout_data import frozen_state
from score_vorticity import read_head
from strong_center import frozen_center
from vorticity_condition import ARMS, HERE, phase_feature


class VorticityIssue:
    def __init__(self, root, scope, seed, arm):
        device()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        self.issue = Issue("strong")
        self.context = Context()
        self.history = frozen_center()
        self.retained = frozen_state()
        self.support = Support()
        self.net, _ = read_head(root / f"{scope}_{seed}", arm)
        self.arm = arm
        self.native_calls = 0

    @torch.inference_mode()
    def __call__(self, observed):
        x = observed[None] if observed.ndim == 4 else observed
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocities")
        x = x.contiguous()
        b, f, _, self.native_calls = acquire(self.issue.native, x)
        assert self.native_calls == 4 * len(x)
        normalized = (f - self.issue.norm["mean"]) / self.issue.norm["scale"]
        direct = b + UNIT * unpack(self.issue.direct(normalized)[0])
        p, refs = self.context(x, b, direct, benchmarks=True)
        keys = ("hist", "support", "history_issue", "center", "scale")
        with torch.autocast(device_type="cuda", dtype=AMP):
            history = tiles(self.history(*[p[k].float() for k in keys], None))
        inp = features_from(x, p["support"].float(), refs)
        for key in ("mag", "odd", "u"):
            inp[key] = inp[key].half()
        center = history + self.retained(*state_inputs(inp, slice(None), "state_carry"))
        library = {k: tiles(v) for k, v in refs.items()}
        cross = observed_stats(x, self.support)["cross"].reshape(len(x), 6, 4, 4, 8, 4)
        cross = cross.mean(2).movedim(1, 3).reshape(len(x), 4, 8, 24)
        bases, _, base, _, knots = project_state(x, history, center, library, cross)
        extra = phase_feature(x, physical(center), physical(history))[self.arm]
        coef = coefficients(self.net, base, extra, inp["unit"][:, 0], knots)
        u, v = bases["center"]
        return physical(center + coef[..., 0, None] * u + coef[..., 1, None] * v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed")
    parser.add_argument("forecast")
    parser.add_argument("--output", type=Path, default=HERE / "screen")
    parser.add_argument("--scope", choices=SCOPES, default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arm", choices=ARMS, default="paired_phase")
    args = parser.parse_args()
    x = torch.as_tensor(np.load(args.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
    candidate = VorticityIssue(args.output, args.scope, args.seed, args.arm)(x)
    np.save(args.forecast, candidate.cpu().numpy())
