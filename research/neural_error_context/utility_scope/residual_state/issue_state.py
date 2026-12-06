"""Issue one 20-step causal correction from a single legal velocity window."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from causal_state import DIRECTION, ResidualState
from direction_data import device, features_from, physical, file_hash
from cadence_data import Context, Issue, AMP, acquire, unpack, UNIT, q_patch, refill
from strong_center import ANCHOR, frozen_center
from issue_alignment import SignedIssue


class StateIssue(SignedIssue):
    def __init__(self, checkpoint):
        device()
        state = torch.load(checkpoint, map_location="cpu")
        self.arm = state["training_role"]
        self.d = DIRECTION.get(self.arm, 0)
        self.c = Context(history_only=self.d == 1)
        self.native = None if self.d == 1 else Issue("strong")
        self.net = ResidualState(state["width"], self.arm).cuda().eval()
        self.net.load_state_dict(state["weight"])
        self.denoises = None
        receipt = Path(checkpoint).with_name(Path(checkpoint).stem + "_identity.json")
        if not receipt.is_file():
            raise FileNotFoundError(f"Checkpoint identity receipt required: {receipt}")
        metadata = json.loads(receipt.read_text())
        if metadata["checkpoint_sha"] != file_hash(Path(checkpoint)):
            raise ValueError("Checkpoint differs from its identity receipt")
        anchor = metadata.get("center_weights")
        if anchor is not None and file_hash(ANCHOR) != anchor:
            raise ValueError("Frozen history center differs from the trained checkpoint")
        self.extra_center = frozen_center() if anchor is not None else None

    def pure_history_context(self, x):
        z = self.c.library(x)
        mem, views = self.c.history_features.caches(x, z, x)
        history, query, scale, previous_center = views["history"]
        ho, mem, q = history.float(), mem.float(), query.float()
        with torch.autocast(device_type="cuda", dtype=AMP):
            older = self.c.history(ho, mem, q, previous_center, scale)
            old = refill(q, q_patch(x, x, older, scale).float(), history=True)
            h = self.c.strong_history(ho, mem, old, older, scale, None)
        patch = refill(q, q_patch(x, x, h, scale).float(), history=True)
        refs = dict(fixed_H=h, older_H=older, fforma6=z[:, :, 0], empirical=z[:, :, 1],
                    persistence=x[:, :, -1:].expand_as(x), past_mean=x.mean(2, True),
                    native=h, strong_direct=h, prior_final=h)
        refs["past_mean"] = refs["past_mean"].expand_as(x)
        return mem, refs, (ho, mem, patch.half().float(), h, scale, None)

    @torch.inference_mode()
    def __call__(self, x):
        if self.extra_center is None:
            return super().__call__(x)
        if x.ndim == 4:
            x = x[None]
        if x.shape[1:] != (2, 20, 32, 64) or not torch.isfinite(x).all():
            raise ValueError("Expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        if self.native is None:
            self.denoises = 0
            support, refs, args = self.pure_history_context(x)
        else:
            b, f, _, self.denoises = acquire(self.native.native, x)
            assert self.denoises == 4 * len(x)
            v = b + UNIT * unpack(self.native.direct((f - self.native.norm["mean"]) / self.native.norm["scale"])[0])
            ctx, refs = self.c(x, b, v, benchmarks=False)
            support = ctx["support"]
            args = (*[ctx[n].float() for n in ("hist", "support", "history_issue", "center", "scale")], None)
        with torch.autocast(device_type="cuda", dtype=AMP):
            h_plus = self.extra_center(*args)
        z = features_from(x, support.float(), refs)
        cond = [z[k][:, self.d].half().float() for k in ("mag", "odd", "u")]
        return h_plus + physical(self.net(*cond, z["unit"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", type=Path)
    p.add_argument("forecast", type=Path)
    p.add_argument("checkpoint", type=Path)
    a = p.parse_args()
    x = torch.as_tensor(np.load(a.history, allow_pickle=False), device="cuda", dtype=torch.float32)
    np.save(a.forecast, StateIssue(a.checkpoint)(x).cpu().numpy())
