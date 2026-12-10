"""Check the standalone forecast against cached physical fields."""

import time

import numpy as np
import pandas as pd
import torch

from direction_data import prepare, subsets
from fit_vorticity import coefficients
from issue_vorticity import VorticityIssue
from kinematics_data import physical
from readout_data import frozen_state
from vorticity_condition import HERE, records


@torch.inference_mode()
def audit():
    role = "sim_validation"
    saved = prepare(role)
    ix = subsets(saved, role)[:8]
    x = saved["x"][ix].cuda()
    entry = VorticityIssue(HERE / "screen", "all", 42, "paired_phase")
    rows, c, y, scale, (u, v), context, knots, features = next(records(role, frozen_state()))
    assert [saved["meta"][i] for i in ix] == rows[:8]
    data = features["paired_phase"]
    assert data.shape[-1] == 228 and data.isfinite().all()
    assert features["zero_phase"].count_nonzero() == 0
    assert not torch.equal(data, features["history_query"])
    assert not torch.equal(data, features["displaced_support"])
    z = coefficients(entry.net, context, data, scale, knots)
    cached = physical(c + z[..., 0, None] * u + z[..., 1, None] * v)[:8]
    live = entry(x)
    assert entry.native_calls == 32
    delta = float((live - cached).abs().max())
    truth = physical(y)[:8]
    cache_risk = (cached - truth).square().mean()
    drift = float(((live - truth).square().mean() / cache_risk - 1).abs())
    assert delta < .001 and drift < .004, (delta, drift)
    samples = []
    for i in range(4):
        torch.cuda.synchronize()
        start = time.monotonic()
        forecast = entry(x[:1])
        torch.cuda.synchronize()
        if i:
            samples.append(1000 * (time.monotonic() - start))
    assert entry.native_calls == 4 and forecast.shape == (1, 2, 20, 32, 64)
    assert forecast.isfinite().all()
    pd.DataFrame([dict(windows=len(ix), denoises=entry.native_calls, max_difference=delta,
                       risk_drift=drift, warm_A100_ms=np.median(samples))]).to_csv(
        HERE / "issue_audit.csv", index=False
    )


if __name__ == "__main__":
    audit()
