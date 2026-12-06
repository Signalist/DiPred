"""Verify real observed label chronology and cold issue against measured cache."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from episode_data import HERE, EPISODES, PACKETS, Support, device, sufficient, load_episode, prepare
from direction_data import physical
from cadence_data import AMP
from strong_center import hist_inputs
from state_data import digest
from local_response import adapt_inputs
from issue_adaptation import AdaptationIssue


def compare_support(x, engine):
    outcomes = []
    for cut in EPISODES:
        original = sufficient(x, cut, engine)
        a = x.clone()
        a[:, :, cut:cut + 4].add_(.083)
        alternative = sufficient(a, cut, engine)
        assert torch.equal(original["key"], alternative["key"])
        assert torch.equal(original["gram"], alternative["gram"])
        gap = (original["cross"] - alternative["cross"]).abs().max().item()
        assert gap > 1e-5
        unchanged = True
        if cut + 4 < x.shape[2]:
            t = x.clone()
            t[:, :, cut + 4:].add_(.045)
            check = sufficient(t, cut, engine)
            unchanged = all(torch.equal(original[n], check[n]) for n in PACKETS)
            assert unchanged
        outcomes.append(dict(cutoff=cut, forecast_inputs_unchanged=True,
                             signed_observed_moment_delta=gap, post_support_unchanged=unchanged))
    return outcomes


@torch.inference_mode()
def run(path, arms):
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    pool = load_episode("sim_validation")
    ref = prepare("sim_validation")
    x = ref["x"][:8].cuda().contiguous()
    chronology = compare_support(x[:2], Support())
    pack = {n: pool[n][:8].cuda() for n in ("h", "y", "u", "mag", "odd", "unit") + PACKETS}
    y, cached_H = physical(pack["y"]), physical(pack["h"])
    rec = []
    for arm in arms:
        issue = AdaptationIssue(path / f"{arm}_42_1800.pt")
        args = adapt_inputs(pack, slice(None), arm)
        c = physical(issue.net(*args))
        if arm.startswith("directed_"):
            assert issue.net(*args, state_mode="zero_signed").abs().max().item() == 0
        with torch.autocast(device_type="cuda", dtype=AMP):
            same_center = issue.extra_center(*hist_inputs(ref, slice(0, 8)))
        from_cache = cached_H + c
        from_batch = issue(x)
        batch_gap = (from_batch - (same_center + c)).abs().max().item()
        center_gap = (cached_H - same_center).abs().max().item()
        official_gap = (from_batch - from_cache).abs().max().item()
        assert batch_gap < 2.5e-5, (arm, batch_gap, center_gap, official_gap)
        timing = []
        for i in range(4):
            torch.cuda.synchronize()
            start = time.monotonic()
            out = issue(x[:1].contiguous())
            torch.cuda.synchronize()
            if i:
                timing.append(1000 * (time.monotonic() - start))
        assert issue.denoises == (0 if arm == "adapt_history" else 4)
        known = (from_cache[:1] - y[:1]).square().mean()
        actual = (out - y[:1]).square().mean()
        drift = (actual / known - 1).abs().item()
        rmse = (out - from_cache[:1]).square().mean().sqrt().item()
        assert drift < .005 and rmse / known.sqrt().item() < .005
        independent = [t.clone() for t in args]
        independent[-1][1] *= -1
        assert torch.equal(issue.net(*independent)[:1], issue.net(*args)[:1])
        rec.append(dict(arm=arm, matched_batch_max=batch_gap, old_center_batch_drift=center_gap,
                        official_batch_gap=official_gap, single_rms=rmse, relative_mse_drift=drift,
                        denoises=issue.denoises, median_ms=float(np.median(timing)), input_sha=digest(x[:1])))
    pd.DataFrame(rec).to_csv(path / "issue_audit.csv", index=False)
    (path / "issue_audit.json").write_text(json.dumps(dict(chronology=chronology,
        independent_samples=True, target_forecast_labels_absent=True, probe_windows=len(x)), indent=2) + "\n")
    np.save("/tmp/dipred-adapt-audit-window.npy", x[0].cpu().numpy())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "screen")
    p.add_argument("--arms", nargs="+", default=["adapt_matrix", "adapt_history"])
    args = p.parse_args()
    run(args.out, args.arms)
