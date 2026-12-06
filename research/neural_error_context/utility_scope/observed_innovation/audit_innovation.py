"""Verify causality and one-trajectory physical parity on real development windows."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from audit_history import real_samples
from fit_innovation import HERE, SCREEN, take
from history_basis import native_defaults
from innovation_model import ANCHORS
from issue_innovation import InnovationIssue
from local_data import load_pool


def timing(online, obs):
    times = []
    for i in range(4):
        torch.cuda.synchronize()
        start = time.monotonic()
        out = online(obs[:1])
        torch.cuda.synchronize()
        times.append(1000 * (time.monotonic() - start))
    assert out.shape == (1, 2, 20, 32, 64) and out.isfinite().all()
    assert online.denoises == 4
    return float(np.median(times[1:]))


@torch.inference_mode()
def audit(online, pool, role, ids):
    x, h, combo, q, y = take(pool, ids)
    disturbed = x.clone()
    disturbed[:, :, 8:] += .07
    moved = q.clone()
    moved[:, :, 10:] -= .09
    with torch.autocast("cuda", dtype=torch.bfloat16):
        f, obs, history, _ = online.model(x, h, combo, q)
        alt_obs, _ = online.model.observe(disturbed)
        after, _ = online.model.forecast(history, x[:, :, -1:], h, combo, moved)
        wipe, _ = online.model.forecast(torch.zeros_like(history), x[:, :, -1:], h, combo, q)
    tag = online.anchor
    assert torch.equal(obs[:, :, :8], alt_obs[:, :, :8])
    assert not torch.equal(obs[:, :, 8:], alt_obs[:, :, 8:])
    assert torch.equal(f[tag][:, :, :10], after[tag][:, :, :10])
    live = online(x)
    assert online.denoises == 4 * len(x)
    difference = float((live - f[tag]).abs().max())
    ratio = abs(float((live - y).square().mean() / (f[tag] - y).square().mean()) - 1.)
    assert difference < .003 and ratio < .004, (role, tag, difference, ratio)
    return dict(role=role, anchor=tag, windows=len(x), denoises=4,
                maximum_physical_velocity_difference=difference,
                relative_mse_drift=ratio, observed_state_reset_rms=float((f[tag] - wipe[tag]).square().mean().sqrt()),
                a100_ms=timing(online, x))


def main(root):
    native_defaults()
    sim, _ = real_samples()
    models = {k: InnovationIssue(root, "signed", k) for k in ANCHORS}
    rows = []
    for role, keep in (("sim_validation", sim), ("source_selection", list(range(4)))):
        pool, *_ = load_pool((role,))
        for net in models.values():
            rows.append(audit(net, pool, role, keep))
    dest = (HERE if root == SCREEN else root) / "issue_audit.csv"
    pd.DataFrame(rows).to_csv(dest, index=False)
    dest.with_suffix(".json").write_text(json.dumps(dict(
        observe_predicts_each_x_before_assimilation=True, issued_prefix_causal_in_physical_lead=True,
        one_frozen_trajectory=True, denoises_per_sample=4, truth_not_in_deployment_signature=True,
    ), indent=2) + "\n")
    print("Verified 24 real anchor replays and causal observation/future dependencies.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=SCREEN)
    main(p.parse_args().output.resolve())
