"""Independent inference of the trained material-coordinate state for one 20-frame window."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cadence_data import AMP, Context, Issue, UNIT, acquire, unpack
from direction_data import features_from, physical
from episode_data import Support, observed_stats
from issue_state import StateIssue
from kinematics_data import device, digest, observed
from material_state import MaterialState, model_inputs
from strong_center import ANCHOR, frozen_center


class MaterialIssue(StateIssue):
    def __init__(self, checkpoint):
        device()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        path = Path(checkpoint)
        receipt = json.loads(path.with_name(path.stem + "_identity.json").read_text())
        if digest(path) != receipt["checkpoint_sha"] or digest(ANCHOR) != receipt["frozen_center"]:
            raise ValueError("Checkpoint identity mismatch")
        saved = torch.load(path, map_location="cpu")
        self.arm = saved["training_role"]
        self.d = int(self.arm == "material_history")
        self.c = Context(history_only=bool(self.d))
        self.native = None if self.d else Issue("strong")
        self.extra_center = frozen_center()
        self.observed_support = Support()
        self.net = MaterialState(saved["width"], self.arm).cuda().eval().requires_grad_(False)
        self.net.load_state_dict(saved["weight"])
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self, x):
        if x.ndim == 4:
            x = x[None]
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64) or not torch.isfinite(x).all():
            raise ValueError("Expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        if self.d:
            mem, refs, args = self.pure_history_context(x)
            self.denoises = 0
        else:
            b, feature, _, self.denoises = acquire(self.native.native, x)
            assert self.denoises == 4 * len(x)
            v = b + UNIT * unpack(self.native.direct((feature - self.native.norm["mean"]) / self.native.norm["scale"])[0])
            ctx, refs = self.c(x, b, v, benchmarks=False)
            mem = ctx["support"]
            args = (*[ctx[n].float() for n in ("hist", "support", "history_issue", "center", "scale")], None)
        with torch.autocast(device_type="cuda", dtype=AMP):
            h = self.extra_center(*args)
        features = features_from(x, mem.float(), refs)
        features.update(kinematics=observed(x)[0].half(),
                        support_cross=observed_stats(x, self.observed_support)["cross"].reshape(len(x), 6, 4, 4, 8, 4)
                        .mean(2).movedim(1, 3).reshape(len(x), 4, 8, 24))
        for key in ("mag", "odd", "u"):
            features[key] = features[key].half()
        return h + physical(self.net(*model_inputs(features, slice(None), self.arm)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed")
    p.add_argument("forecast")
    p.add_argument("checkpoint")
    a = p.parse_args()
    x = torch.as_tensor(np.load(a.observed, allow_pickle=False), device="cuda", dtype=torch.float32)
    np.save(a.forecast, MaterialIssue(a.checkpoint)(x).cpu().numpy())
