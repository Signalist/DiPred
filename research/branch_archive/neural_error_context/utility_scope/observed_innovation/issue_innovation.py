"""Issue a learned observed-innovation forecast from one physical input window."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cadence_data import Context, Issue, UNIT, acquire, unpack
from fit_innovation import SCREEN, restore
from history_basis import XOnlyCenter, native_defaults
from innovation_model import ANCHORS, MODES
from kinematics_data import device, physical


class InnovationIssue:
    def __init__(self, root, mode, anchor, seed=42):
        device()
        native_defaults()
        self.model, _ = restore(root, seed, mode)
        self.anchor = anchor
        self.native = Issue("strong")
        self.context = Context()
        self.history = XOnlyCenter()
        self.denoises = 0

    @torch.inference_mode()
    def from_observed(self, observed):
        x = observed[None] if observed.ndim == 4 else observed
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        q, trace, _, self.denoises = acquire(self.native.native, x)
        assert self.denoises == 4 * len(x)
        norm = self.native.norm
        direct = q + UNIT * unpack(self.native.direct((trace - norm["mean"]) / norm["scale"])[0])
        _, refs = self.context(x, q, direct, benchmarks=True)
        historical, *_ = self.history(x)
        return x, physical(historical), refs["ordinary_logit"], q

    @torch.inference_mode()
    def __call__(self, observed):
        fields = self.from_observed(observed)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction, *_ = self.model(*fields, anchors=(self.anchor,))
        return prediction[self.anchor]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("anchor", choices=ANCHORS)
    p.add_argument("mode", choices=MODES)
    p.add_argument("observed", type=Path)
    p.add_argument("forecast", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=SCREEN)
    a = p.parse_args()
    x = torch.as_tensor(np.load(a.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
    field = InnovationIssue(a.output, a.mode, a.anchor, seed=a.seed)(x)
    np.save(a.forecast, field.cpu().numpy())
