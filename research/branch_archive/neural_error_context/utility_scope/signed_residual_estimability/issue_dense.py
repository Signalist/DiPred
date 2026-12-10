"""Issue a trained signed dense residual using only the twenty observed frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_hindcast import ARMS, ROOT, DenseHead, condition_field, design, support_error
from estimability_data import CENTRES
from issue_probe import FrozenIssue
from kinematics_data import digest, physical


class DenseIssue(FrozenIssue):
    def __init__(self, centre, arm, seed=42, root=ROOT):
        super().__init__(centre)
        self.arm = arm
        weight = root / str(seed) / f"{arm}.pt"
        info = json.loads(weight.with_suffix(".json").read_text())
        assert info["weight"] == digest(weight)
        self.net = DenseHead().cuda().eval()
        self.net.load_state_dict(torch.load(weight, map_location="cpu"))

    @torch.inference_mode()
    def __call__(self, obs):
        x, q, base, _, _, _ = self.context_from_observed(obs)
        c = physical(base)
        arm = condition_field(self.arm, x, support_error(x, self.support))
        f, ctx, scale = design(x, q, c, x.new_full((len(x),), CENTRES.index(self.centre)), arm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d = self.net(f, ctx, scale)
        return c + d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("centre", choices=CENTRES)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("observed", type=Path)
    p.add_argument("forecast", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=ROOT)
    a = p.parse_args()
    obs = torch.as_tensor(np.load(a.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
    result = DenseIssue(a.centre, a.arm, a.seed, a.output)(obs)
    np.save(a.forecast, result.cpu().numpy())
