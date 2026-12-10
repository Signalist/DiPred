"""Issue a fitted diagnostic correction from one observed velocity sequence."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cadence_data import Context, Issue, UNIT, acquire, unpack
from direction_data import tiles
from estimability_data import CENTRES, HERE, MODES, Support, action_features, response
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device, digest, physical
CAP = 1.0


def coefficient(local, fit, scale):
    return (local @ fit[:-1] + fit[-1]).clamp(-CAP, CAP) * scale[:, None]


class FrozenIssue:
    def __init__(self, centre):
        device()
        native_defaults()
        self.centre = centre
        self.native = Issue("strong")
        self.context = Context() if centre == "ordinary_logit" else None
        self.history = XOnlyCenter()
        self.support = Support()
        self.denoises = 0

    @torch.inference_mode()
    def context_from_observed(self, x):
        x = x[None] if x.ndim == 4 else x
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        q, features, _, self.denoises = acquire(self.native.native, x)
        assert self.denoises == 4 * len(x)
        _, h, library, scale = self.history(x)
        base = h
        if self.context is not None:
            norm = self.native.norm
            direct = q + UNIT * unpack(self.native.direct((features - norm["mean"]) / norm["scale"])[0])
            _, refs = self.context(x, q, direct, benchmarks=True)
            base = tiles(refs["ordinary_logit"])
        return x, q, base, h, library, scale


class ProbeIssue(FrozenIssue):
    def __init__(self, centre, arm):
        super().__init__(centre)
        self.arm = arm
        weights = HERE / "screen/weights.pt"
        note = json.loads(weights.with_name("receipt.json").read_text())
        assert note["weights"] == digest(weights) and note["cap"] == CAP
        self.coef = torch.load(weights, map_location="cpu")[f"{centre}/{arm}"]["all"].cuda()

    @torch.inference_mode()
    def __call__(self, x):
        x, q, base, h, library, scale = self.context_from_observed(x)
        e, m = response(x, self.support)
        axis, data = action_features(x, base, h, library, scale, q, e, m)
        gain = coefficient(data[self.arm], self.coef, scale)
        return physical(base + gain[..., None] * axis)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("centre", choices=CENTRES)
    p.add_argument("arm", choices=MODES)
    p.add_argument("observed", type=Path)
    p.add_argument("forecast", type=Path)
    args = p.parse_args()
    x = torch.as_tensor(np.load(args.observed, allow_pickle=False), device="cuda", dtype=torch.float32)
    result = ProbeIssue(args.centre, args.arm)(x)
    np.save(args.forecast, result.cpu().numpy())
