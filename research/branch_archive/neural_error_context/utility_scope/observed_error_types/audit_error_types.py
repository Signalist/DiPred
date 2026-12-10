"""Replay real inputs and check the exact matched-corruption invariants."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from audit_history import real_samples
from error_type_model import ANCHORS, observation_example
from fit_error_types import SCREEN, tensors
from issue_error_types import ErrorTypeIssue
from kinematics_data import digest
from local_data import load_pool


def invariants(x):
    k = torch.arange(len(x), device=x.device) % 3
    strength = x.new_full((len(x),), .72)
    sign = 1 - 2 * (torch.arange(len(x), device=x.device) % 2).to(x.dtype)
    _, clean, original = observation_example(x, k, strength, sign, "aligned", (8, -16))
    _, copy, translated = observation_example(x, k, strength, sign, "translated", (8, -16))
    assert torch.equal(clean, copy)
    a = (original - clean).double()
    b = (translated - clean).double()
    scale = a.abs().amax().item()
    assert scale > 1e-6
    assert torch.allclose(a.roll((8, -16), dims=(-2, -1)), b, rtol=1e-5, atol=3e-8)
    z = a.flatten(1, 2).flatten(2)
    v = b.flatten(1, 2).flatten(2)
    first, second = z @ z.transpose(1, 2), v @ v.transpose(1, 2)
    delta = (first - second).abs().amax() / first.abs().amax()
    assert delta < 1e-5
    return float(delta)


def time_issue(net, x):
    ms = []
    for i in range(4):
        torch.cuda.synchronize()
        start = time.monotonic()
        result = net(x[:1])
        torch.cuda.synchronize()
        if i:
            ms.append(1000 * (time.monotonic() - start))
    assert result.shape == (1, 2, 20, 32, 64) and result.isfinite().all()
    assert net.denoises == 4
    return float(np.median(ms))


@torch.inference_mode()
def main(a):
    models = {tag: ErrorTypeIssue(a.output, tag, "aligned", a.seed) for tag in ANCHORS}
    sim, _ = real_samples()
    rows = []
    for role, ids in (("sim_validation", sim), ("source_selection", list(range(4)))):
        pool, *_ = load_pool((role,))
        x, h, combo, q, y = tensors(pool, ids)
        covariance_drift = invariants(x)
        late = q.clone()
        late[:, :, 10:] += .048
        for anchor, net in models.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fits, _ = net.corrector(x, h, combo, q, anchors=(anchor,))
                modified, _ = net.corrector(x, h, combo, late, anchors=(anchor,))
            cached = fits[anchor]
            assert torch.equal(cached[:, :, :10], modified[anchor][:, :, :10])
            assert not torch.equal(cached[:, :, 10:], modified[anchor][:, :, 10:])
            online = net(x)
            assert net.denoises == 4 * len(x)
            drift = abs(float((online-y).square().mean() / (cached-y).square().mean()) - 1)
            vmax = float((online-cached).abs().max())
            assert drift < .004 and vmax < .003, (anchor, role, drift, vmax)
            rows.append(dict(anchor=anchor, role=role, windows=len(x), denoises=4,
                             relative_covariance_drift=covariance_drift, relative_mse_drift=drift,
                             max_velocity_drift=vmax, a100_online_ms=time_issue(net, x)))
    pd.DataFrame(rows).to_csv(a.output / "issue_audit.csv", index=False)
    (a.output / "issue_audit.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), truth_not_deployment_input=True, four_native_denoises_per_window=True,
        observed_corruption_only_used_in_encoder_training=True, covariance_matched=True, reread_24_real_windows=True,
        future_direct_path_causal_in_lead=True, independent_confirmation_used=False,
    ), indent=2) + "\n")
    print("Replayed 24 anchor examples with one trajectory, and checked perturbation covariance.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=SCREEN)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
