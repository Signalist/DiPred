"""Standalone 20-to-20 velocity forecast with a frozen DiPred issue."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cadence_data import AMP, Context, Issue, UNIT, acquire, unpack
from causal_state import state_inputs
from direction_data import features_from, physical, tiles
from episode_data import Support, observed_stats
from fit_leads import SCOPES
from kinematics_data import device
from lead_data import ARMS, HERE, local_tokens, select_inputs
from lead_model import rank
from phase_data import project_state
from readout_data import frozen_state
from score_leads import model
from strong_center import frozen_center


class LeadIssue:
    def __init__(self, root, scope, seed, arm):
        device()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        self.native = Issue("strong")
        self.context = Context()
        self.history = frozen_center()
        self.centre_residual = frozen_state()
        self.support = Support()
        self.readout, _ = model(root / f"{scope}_{seed}", arm)
        self.arm = arm
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self, x):
        x = x[None] if x.ndim == 4 else x
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        b, f, _, self.denoises = acquire(self.native.native, x)
        assert self.denoises == 4 * len(x)
        normalized = (f - self.native.norm["mean"]) / self.native.norm["scale"]
        direct = b + UNIT * unpack(self.native.direct(normalized)[0])
        pack, refs = self.context(x, b, direct, benchmarks=True)
        keys = ("hist", "support", "history_issue", "center", "scale")
        with torch.autocast(device_type="cuda", dtype=AMP):
            h = tiles(self.history(*[pack[k].float() for k in keys], None))
        inputs = features_from(x, pack["support"].float(), refs)
        for key in ("mag", "odd", "u"):
            inputs[key] = inputs[key].half()
        center = h + self.centre_residual(*state_inputs(inputs, slice(None), "state_carry"))
        cross = observed_stats(x, self.support)["cross"].reshape(len(x), 6, 4, 4, 8, 4)
        cross = cross.mean(2).movedim(1, 3).reshape(len(x), 4, 8, 24)
        basis, _, context, pure, _ = project_state(x, h, center, {k: tiles(y) for k, y in refs.items()}, cross)
        axes = basis["center"]
        scale = inputs["unit"][:, 0]
        local, only = local_tokens(x, center, h, tiles(b), axes, scale)
        xdata, local = select_inputs(context, pure, local, only, self.arm)
        z, _ = self.readout(xdata, local, scale, rank(self.arm))
        return physical(center + z[..., 0, None] * axes[0] + z[..., 1, None] * axes[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed")
    p.add_argument("forecast")
    p.add_argument("--arm", choices=ARMS, default="prefix")
    p.add_argument("--scope", choices=SCOPES, default="all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=HERE / "screen")
    args = p.parse_args()
    observed = torch.as_tensor(np.load(args.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
    forecast = LeadIssue(args.output, args.scope, args.seed, args.arm)(observed)
    np.save(args.forecast, forecast.cpu().numpy())
