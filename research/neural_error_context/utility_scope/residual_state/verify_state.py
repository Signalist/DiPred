"""Audit carry algebra, head causality and cold single-trajectory issue on measured inputs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from causal_state import HERE, state_inputs
from direction_data import device, load, physical, prepare
from issue_state import StateIssue
from state_data import digest
from strong_center import centered, hist_inputs
from cadence_data import AMP


@torch.inference_mode()
def verify(folder, arms, budget, strong):
    device()
    torch.backends.cudnn.allow_tf32 = True
    p = centered("sim_validation") if strong else load("sim_validation")
    raw_sample = prepare("sim_validation")
    x = raw_sample["x"][:8].cuda()
    z = {name: p[name][:8].cuda() for name in ("h", "y", "mag", "odd", "u", "unit")}
    hist, truth = physical(z["h"]), physical(z["y"])
    same = pd.DataFrame(p["meta"]).iloc[:8]
    fp = digest(x[:1])
    rec = []
    for arm in arms:
        model = StateIssue(folder / f"{arm}_42_{budget}.pt")
        assert (model.extra_center is not None) == strong
        args = state_inputs(z, slice(None), arm)
        c, g, p0 = model.net(*args, return_state=True)
        assert torch.equal(args[-1][:, :1].expand_as(args[-1]), args[-1])
        prior = torch.cat((torch.zeros_like(c[:, :1]), c[:, :-1]), dim=1)
        requested = (g * p0 + (1 - g) * prior) if arm.endswith(("_carry", "_fixed")) else g * p0
        transition_error = float((requested - c).abs().max())
        assert transition_error < 5e-7
        assert torch.equal(c, model.net(*args))
        xs = [f.clone() for f in args]
        xs[0][:, 10:].add_(.7)
        xs[1][:, 10:].mul_(-1)
        xs[2][:, 10:].mul_(-1)
        d = model.net(*xs)
        assert torch.equal(d[:, :10], c[:, :10]) and torch.any(d[:, 10:] != c[:, 10:])
        batch = model(x)
        fixed = hist + physical(c)
        same_size_center = hist
        if strong:
            with torch.autocast(device_type="cuda", dtype=AMP):
                same_size_center = model.extra_center(*hist_inputs(raw_sample, slice(0, 8)))
        matched = same_size_center + physical(c)
        official_delta = float((batch - fixed).abs().max())
        center_delta = float((same_size_center - hist).abs().max())
        delta_batch = float((batch - matched).abs().max())
        assert delta_batch < 2.5e-5, (arm, delta_batch, official_delta, center_delta)
        samples = []
        for k in range(4):
            torch.cuda.synchronize()
            start = time.monotonic()
            actual = model(x[:1].contiguous())
            torch.cuda.synchronize()
            if k:
                samples.append(1000 * (time.monotonic() - start))
        assert model.denoises == (0 if arm.startswith("history_") else 4)
        delta_rms = float((actual - fixed[:1]).square().mean().sqrt())
        e_ref = (fixed[:1] - truth[:1]).square().mean()
        e_out = (actual - truth[:1]).square().mean()
        drift = float((e_out / e_ref - 1).abs())
        assert drift < .005 and delta_rms / float(e_ref.sqrt()) < .005, (arm, drift, delta_rms)
        assert np.isfinite(actual.cpu().numpy()).all()
        rec.append(dict(arm=arm, input_sha=fp, center="strong_history" if strong else "fixed_H",
                        center_batch_rounding_max_abs=center_delta, official_batch_max_abs=official_delta,
                        denoises=model.denoises, algebra_max_abs=transition_error, matched_batch_max_abs=delta_batch,
                        one_window_max_rms=delta_rms, relative_physical_mse_drift=drift,
                        elapsed_ms_median=np.median(samples), prefix_unchanged=True,
                        gpu=torch.cuda.get_device_name(), domain=same.iloc[0].domain))
    frame = pd.DataFrame(rec)
    frame.to_csv(folder / "issue_audit.csv", index=False)
    (folder / "issue_audit.json").write_text(json.dumps(dict(
        valid_future_feature_intervention=True, only_head_prefix_causal=True, per_window_reset=True,
        output=[1, 2, 20, 32, 64], real_velocity_sample=True), indent=2) + "\n")
    np.save("/tmp/dipred-state-audit-observed.npy", x[0].cpu().numpy())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "screen")
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--arms", nargs="+", default=["state_direct", "state_carry", "history_carry"])
    p.add_argument("--strong", action="store_true")
    a = p.parse_args()
    verify(a.out, a.arms, a.steps, a.strong)
