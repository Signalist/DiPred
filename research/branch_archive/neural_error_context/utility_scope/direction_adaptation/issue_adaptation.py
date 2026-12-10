"""Single-window issue with a local response estimated from observed velocity."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from episode_data import device, file_hash, observed_stats, Support, ANCHOR
from cadence_data import Context, Issue, acquire, unpack, UNIT, AMP
from direction_data import features_from, physical
from strong_center import frozen_center
from issue_state import StateIssue
from local_response import DirectionAdapter, adapt_inputs
from validation_response import ValidatedResponse


class AdaptationIssue(StateIssue):
    def __init__(self, path):
        device()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        path = Path(path)
        rec = json.loads(path.with_name(path.stem + "_identity.json").read_text())
        if rec["checkpoint_sha"] != file_hash(path) or rec["center"] != file_hash(ANCHOR):
            raise ValueError("Checkpoint or frozen history differs from the training receipt")
        weights = torch.load(path, map_location="cpu")
        self.arm = weights["training_role"]
        self.d = int(self.arm == "adapt_history")
        self.c = Context(history_only=bool(self.d))
        self.native = None if self.d else Issue("strong")
        self.extra_center = frozen_center()
        self.support = Support()
        model = ValidatedResponse if self.arm.startswith("check_") else DirectionAdapter
        self.net = model(weights["width"], self.arm).cuda().eval().requires_grad_(False)
        self.net.load_state_dict(weights["weight"])
        self.denoises = None

    @torch.inference_mode()
    def __call__(self, x):
        if x.ndim == 4:
            x = x[None]
        if x.shape[1:] != (2, 20, 32, 64) or not torch.isfinite(x).all():
            raise ValueError("Expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        if self.native is None:
            self.denoises = 0
            mem, ref, args = self.pure_history_context(x)
        else:
            b, f, _, self.denoises = acquire(self.native.native, x)
            assert self.denoises == 4 * len(x)
            v = b + UNIT * unpack(self.native.direct((f - self.native.norm["mean"]) / self.native.norm["scale"])[0])
            state, ref = self.c(x, b, v, benchmarks=False)
            mem = state["support"]
            args = (*[state[n].float() for n in ("hist", "support", "history_issue", "center", "scale")], None)
        with torch.autocast(device_type="cuda", dtype=AMP):
            h = self.extra_center(*args)
        data = features_from(x, mem.float(), ref)
        data.update(observed_stats(x, self.support))
        for k in ("mag", "odd", "u"):
            data[k] = data[k].half()
        return h + physical(self.net(*adapt_inputs(data, slice(None), self.arm)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed", type=Path)
    p.add_argument("forecast", type=Path)
    p.add_argument("checkpoint", type=Path)
    a = p.parse_args()
    x = torch.as_tensor(np.load(a.observed, allow_pickle=False), device="cuda", dtype=torch.float32)
    np.save(a.forecast, AdaptationIssue(a.checkpoint)(x).cpu().numpy())
