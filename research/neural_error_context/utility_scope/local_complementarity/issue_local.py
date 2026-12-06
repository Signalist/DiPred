"""Issue the frozen forecast pair and its causal correction from observed velocities."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cadence_data import Context, Issue, UNIT, acquire, unpack
from dense_hindcast import support_error
from episode_data import Support
from fit_local import SCREEN, load_model
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device, physical
from local_data import MODES, inputs


class LocalIssue:
    def __init__(self, root, mode, seed=42):
        device()
        native_defaults()
        self.model, _ = load_model(root, seed, mode)
        self.native = Issue("strong")
        self.context = Context()
        self.history = XOnlyCenter()
        self.support = Support()
        self.denoises = 0

    @torch.inference_mode()
    def fields(self, observed):
        x = observed[None] if observed.ndim == 4 else observed
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        q, state, _, self.denoises = acquire(self.native.native, x)
        assert self.denoises == 4 * len(x)
        norm = self.native.norm
        direct = q + UNIT * unpack(self.native.direct((state - norm["mean"]) / norm["scale"])[0])
        _, reference = self.context(x, q, direct, benchmarks=True)
        h, *_ = self.history(x)
        return x, physical(h), reference["ordinary_logit"], q, support_error(x, self.support)

    @torch.inference_mode()
    def __call__(self, observed):
        x, h, combo, native, err = self.fields(observed)
        f, s = inputs(x, h, combo, native, err)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction, *_ = self.model(f, s, h, combo)
        return prediction


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=MODES)
    p.add_argument("observed", type=Path)
    p.add_argument("forecast", type=Path)
    p.add_argument("--output", type=Path, default=SCREEN)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    x = torch.as_tensor(np.load(a.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
    result = LocalIssue(a.output, a.arm, a.seed)(x)
    np.save(a.forecast, result.cpu().numpy())
