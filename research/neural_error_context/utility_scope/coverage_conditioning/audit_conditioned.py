"""Compare a real single-trajectory issue to the stored training lineage."""

import json
import time

import numpy as np
import pandas as pd
import torch

from coverage_splits import CYLINDER, HERE
from direction_data import prepare, subsets
from issue_conditioned import CoverageIssue
from kinematics_data import physical
from lead_data import fields
from observation_profile import profile
from readout_data import frozen_state


@torch.inference_mode()
def verify_issue():
    root = HERE / "screen" / "gap0_blocked"
    split = json.loads((root / "selection.json").read_text())
    targets = set(split["query_files"])
    raw = prepare("sim_validation")
    markers = {tuple(raw["meta"][i][key] for key in ("domain", "file", "origin", "rate")): i
               for i in subsets(raw, "sim_validation")}
    selected = []
    for rows, centre, y, scale, (u, v), (full, _, local, _) in fields("sim_validation", frozen_state()):
        ix = [i for i, r in enumerate(rows) if r["domain"] == CYLINDER and r["file"] in targets]
        for k in ix:
            m = rows[k]
            j = markers[tuple(m[k] for k in ("domain", "file", "origin", "rate"))]
            selected.append((raw["x"][j].cuda(), centre[k], y[k], scale[k], u[k], v[k], full[k], local[k]))
        if len(selected) >= 8:
            break
    batch = [torch.stack(c) for c in zip(*selected[:8])]
    x, c, y, scale, u, v, context, local = batch
    issue = CoverageIssue(root / "coverage_42")
    z, _ = issue.readout(context, local, scale, 0)
    current = profile(context, "coverage", issue.readout.reference)
    modify = context.clone()
    modify[..., 19:] += .51
    torch.testing.assert_close(current, profile(modify, "coverage", issue.readout.reference), rtol=0, atol=0)
    cached = physical(c + z[..., 0, None] * u + z[..., 1, None] * v)
    issued = issue(x)
    assert issue.denoises == 32 and len(x) == 8
    delta = float((issued - cached).abs().max())
    truth = physical(y)
    drift = abs(float((issued - truth).square().mean() / (cached - truth).square().mean()) - 1)
    assert delta < .001 and drift < .004, (delta, drift)
    times = []
    for n in range(4):
        torch.cuda.synchronize()
        t = time.monotonic()
        sample = issue(x[:1])
        torch.cuda.synchronize()
        if n:
            times.append((time.monotonic() - t) * 1000)
    assert sample.shape == (1, 2, 20, 32, 64) and sample.isfinite().all() and issue.denoises == 4
    pd.DataFrame([dict(arm="blocked_coverage", max_difference=delta, mse_drift=drift,
                       denoises=issue.denoises, windows=len(x), warm_A100_ms=np.median(times),
                       feature_depends_only_on_observed_channels=True)]).to_csv(
        HERE / "issue_audit.csv", index=False
    )


if __name__ == "__main__":
    verify_issue()
