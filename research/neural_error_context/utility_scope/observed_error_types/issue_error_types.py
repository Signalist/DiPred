"""Issue an error-coordinate forecast from physical observed velocities alone."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cadence_data import Context, Issue, UNIT, acquire, unpack
from error_type_model import ANCHORS, ARMS
from fit_error_types import SCREEN, restore
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device, physical


class ErrorTypeIssue:
    def __init__(self, root, anchor, arm, seed=42):
        device()
        native_defaults()
        self.corrector, _ = restore(root, seed, arm)
        self.anchor = anchor
        self.native = Issue("strong")
        self.context = Context()
        self.history = XOnlyCenter()
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self, observed):
        x = observed[None] if observed.ndim == 4 else observed
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite physical velocities in [N,2,20,32,64]")
        x = x.contiguous()
        q, trace, _, self.denoises = acquire(self.native.native, x)
        assert self.denoises == 4 * len(x)
        norm = self.native.norm
        direct = q + UNIT * unpack(self.native.direct((trace - norm["mean"]) / norm["scale"])[0])
        _, refs = self.context(x, q, direct, benchmarks=True)
        history, *_ = self.history(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output, _ = self.corrector(x, physical(history), refs["ordinary_logit"], q, anchors=(self.anchor,))
        return output[self.anchor]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("anchor", choices=ANCHORS)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("observed", type=Path)
    p.add_argument("forecast", type=Path)
    p.add_argument("--output", type=Path, default=SCREEN)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    field = torch.as_tensor(np.load(a.observed, allow_pickle=False), device="cuda", dtype=torch.float32)
    result = ErrorTypeIssue(a.output, a.anchor, a.arm, a.seed)(field)
    np.save(a.forecast, result.cpu().numpy())
