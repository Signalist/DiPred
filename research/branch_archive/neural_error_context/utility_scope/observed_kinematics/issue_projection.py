"""Issue the signed projection control with its recorded information boundary."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cadence_data import AMP, Context, Issue, UNIT, acquire, unpack
from direction_data import physical, tiles
from fit_probe import ProjectionProbe
from issue_state import StateIssue
from kinematics_data import device, digest, issue_features
from strong_center import ANCHOR, frozen_center


class ProjectionIssue(StateIssue):
    def __init__(self, checkpoint):
        device()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        path = Path(checkpoint)
        identity = json.loads(path.with_suffix(".json").read_text())
        if (digest(path) != identity["checkpoint"]
                or any(digest(ANCHOR) != d["anchor"] for d in identity["data"].values())):
            raise ValueError("Checkpoint identity mismatch")
        weights = torch.load(path, map_location="cpu")
        self.arm = weights["arm"]
        self.d = int(self.arm == "history")
        self.c = Context(history_only=bool(self.d))
        self.native = None if self.d else Issue("strong")
        self.extra_center = frozen_center()
        self.net = ProjectionProbe().cuda().eval().requires_grad_(False)
        self.net.load_state_dict(weights["weights"])
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self, x):
        if x.ndim == 4:
            x = x[None]
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("Expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        if self.d:
            _, refs, args = self.pure_history_context(x)
            self.denoises = 0
        else:
            b, f, _, self.denoises = acquire(self.native.native, x)
            assert self.denoises == 4 * len(x)
            v = b + UNIT * unpack(self.native.direct((f-self.native.norm["mean"])/self.native.norm["scale"])[0])
            p, refs = self.c(x, b, v, benchmarks=False)
            args = (*[p[n].float() for n in ("hist", "support", "history_issue", "center", "scale")], None)
        with torch.autocast(device_type="cuda", dtype=AMP):
            h = self.extra_center(*args)
        desc = issue_features(x, tiles(h), refs, history=bool(self.d))
        axis = "history" if self.d else "native"
        extra = desc["extra"].half()
        if self.arm == "base":
            extra = torch.zeros_like(extra)
        if self.arm == "displaced":
            extra = extra.roll((1, 2), dims=(2, 3))
        f = torch.cat((desc["base"].half(), extra), -1).movedim(-1, 1).contiguous().float()
        amplitude, _ = self.net(f, desc["unit"])
        return h + physical(amplitude[..., None] * desc["direction"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed")
    p.add_argument("forecast")
    p.add_argument("checkpoint")
    a = p.parse_args()
    x = torch.as_tensor(np.load(a.observed, allow_pickle=False), device="cuda", dtype=torch.float32)
    np.save(a.forecast, ProjectionIssue(a.checkpoint)(x).cpu().numpy())
