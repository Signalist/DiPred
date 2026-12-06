"""Audit actual standalone issue fields and temporal dependencies."""

import time

import numpy as np
import pandas as pd
import torch

from direction_data import prepare, subsets
from issue_leads import LeadIssue
from kinematics_data import physical
from lead_data import HERE, fields, select_inputs
from lead_model import rank
from readout_data import frozen_state


@torch.inference_mode()
def audit():
    role = "sim_validation"
    raw = prepare(role)
    subset = subsets(raw, role)[:8]
    x = raw["x"][subset].cuda().contiguous()
    meta, center, truth, scale, (u, v), inputs = next(fields(role, frozen_state()))
    assert [raw["meta"][i] for i in subset] == meta[:8]
    report = []
    for arm in ("prefix", "recurrent1", "recurrent4"):
        handler = LeadIssue(HERE / "screen", "all", 42, arm)
        context, local = select_inputs(*inputs, arm)
        lags = rank(arm)
        z, hidden = handler.readout(context, local, scale, lags)
        change = local.clone()
        change[:, 12:, :, :, 2:] += .37
        test, _ = handler.readout(context, change, scale, lags)
        torch.testing.assert_close(test[:, :12], z[:, :12], rtol=0, atol=0)
        assert not torch.equal(test[:, 12:], z[:, 12:])
        reset_delta = None
        if lags:
            detached, _ = handler.readout(context, local, scale, lags, "detach")
            torch.testing.assert_close(detached, z, rtol=0, atol=0)
            reset, _ = handler.readout(context, local, scale, lags, "reset")
            torch.testing.assert_close(reset[:, :1], z[:, :1], rtol=0, atol=0)
            reset_delta = float((reset[:, 1:] - z[:, 1:]).square().mean().sqrt())
            assert reset_delta > 0
        cached = physical(center + z[..., 0, None] * u + z[..., 1, None] * v)[:8]
        y = physical(truth)[:8]
        issued = handler(x)
        assert handler.denoises == 32
        delta = float((cached - issued).abs().max())
        drift = abs(float((issued - y).square().mean() / (cached - y).square().mean()) - 1)
        assert delta < .001 and drift < .004, (arm, delta, drift)
        duration = []
        for rep in range(4):
            torch.cuda.synchronize()
            start = time.monotonic()
            pred = handler(x[:1])
            torch.cuda.synchronize()
            if rep:
                duration.append((time.monotonic() - start) * 1000)
        assert pred.shape == (1, 2, 20, 32, 64) and pred.isfinite().all() and handler.denoises == 4
        report.append(dict(arm=arm, denoises=handler.denoises, windows=len(x), max_diff=delta,
                           mse_drift=drift, warm_A100_ms=np.median(duration),
                           past_tokens_unchanged=True, state_var=float(hidden.var(-1).mean()),
                           reset_coefficient_rms=reset_delta))
    pd.DataFrame(report).to_csv(HERE / "issue_audit.csv", index=False)


if __name__ == "__main__":
    audit()
