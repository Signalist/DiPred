"""Check real-window replay, causal cutoffs and the online DiPred budget."""

import json
import time

import numpy as np
import pandas as pd
import torch

from audit_history import real_samples
from dense_hindcast import ROOT, batch, dataset
from estimability_data import CENTRES, HERE, Support, samples
from history_basis import native_defaults
from issue_dense import DenseIssue
from issue_probe import ProbeIssue, coefficient
from kinematics_data import physical


def timing(issue, obs):
    times = []
    for _ in range(4):
        torch.cuda.synchronize()
        start = time.monotonic()
        pred = issue(obs[:1])
        torch.cuda.synchronize()
        times.append((time.monotonic() - start) * 1000)
    assert pred.shape == (1, 2, 20, 32, 64) and pred.isfinite().all()
    assert issue.denoises == 4
    return float(np.median(times[1:]))


def measure(issue, family, x, target, replay):
    live = issue(x)
    assert issue.denoises == 4 * len(x)
    shift = float((live - replay).abs().max())
    drift = abs(float((live - target).square().mean() / (replay - target).square().mean()) - 1)
    assert shift < .003 and drift < .015, (family, issue.centre, shift, drift)
    return dict(family=family, centre=issue.centre, windows=len(x), denoises_per_window=4,
                max_velocity_drift=shift, physical_mse_drift=drift, wall_ms_A100=timing(issue, x))


@torch.inference_mode()
def main():
    native_defaults()
    ids, (obs, *_) = real_samples()
    support = Support()
    assert obs.shape == (8, 2, 20, 32, 64)
    for cut in (8, 12, 16):
        perturb = obs.clone()
        perturb[:, :, cut:] += 17
        orig, _ = support.forecasts(obs[:, :, :cut].contiguous())
        edit, _ = support.forecasts(perturb[:, :, :cut].contiguous())
        assert torch.equal(orig, edit)
    offsets = 0
    cached = {c: [] for c in CENTRES}
    y = []
    probes = {c: ProbeIssue(c, "signed") for c in CENTRES}
    for rows, target, scale, outputs in samples("sim_validation", support):
        chosen = [i for i in range(len(rows)) if offsets + i in ids]
        offsets += len(rows)
        if chosen:
            y.append(target[chosen])
            for centre, (base, axis, bits) in outputs.items():
                z = coefficient(bits["signed"][chosen], probes[centre].coef, scale[chosen])
                cached[centre].append(physical(base[chosen] + z[..., None] * axis[chosen]))
        if offsets > max(ids):
            break
    y = torch.cat(y)
    log = [measure(probes[c], "probe", obs, y, torch.cat(cached[c])) for c in CENTRES]
    _, train = dataset(("sim_validation",), support)
    assert torch.equal(train["x"][ids], obs)
    for folder in (ROOT, HERE / "dense_fixed_scale"):
        for i, centre in enumerate(CENTRES):
            candidate = DenseIssue(centre, "signed", root=folder)
            base, truth, f, ctx, scale = batch(train, ids, "signed", centre_index=i)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                d = candidate.net(f, ctx, scale)
            log.append(measure(candidate, folder.name, obs, truth, base + d))
    path = HERE / "issue_audit.csv"
    pd.DataFrame(log).to_csv(path, index=False)
    path.with_suffix(".json").write_text(json.dumps(dict(
        conditions=["strong_H", "ordinary_logit"], observed_frames=20, forecast_frames=20,
        unchanged_prefix_under_suffix_intervention=True, cuts=[8, 12, 16],
        no_future_fields_in_inference=True, dense_seed=42,
    ), indent=2) + "\n")
    print("Audit checked six online paths, 20 native replay leads and causal hindcasts.", flush=True)


if __name__ == "__main__":
    main()
