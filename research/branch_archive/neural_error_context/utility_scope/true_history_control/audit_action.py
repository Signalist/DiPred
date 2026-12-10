"""Compare the standalone issue to cached-frame scoring and count denoising calls."""

import json
from unittest.mock import patch

import pandas as pd
import torch

from audit_history import denied, real_samples, timed
from cadence_data import Native
from history_basis import HERE, XOnlyCenter, native_defaults
from issue_action import ActionIssue
from kinematics_data import physical
from learn_action import ARMS, fields
from score_action import increment


@torch.inference_mode()
def main():
    native_defaults()
    indices, (x, *_) = real_samples()
    fit = HERE / "learned_action" / "all_42"
    depot = {arm: [] for arm in ARMS}
    current = 0
    for rows, c, y, scale, ctx, arms in fields("sim_validation", XOnlyCenter()):
        ids = [k for k in range(len(rows)) if current + k in indices]
        if ids:
            for arm, (axes, local) in arms.items():
                depot[arm].append((c[ids], y[ids], scale[ids], ctx[ids], local[ids],
                                   *(v[ids] for v in axes)))
        current += len(rows)
        if current > max(indices):
            break

    def measure(handler):
        arm = handler.arm
        base, truth, scale, ctx, local, *axes = [torch.cat(vals) for vals in zip(*depot[arm])]
        cached = physical(base) + increment(handler.readout, ctx, local, scale, axes)
        live = handler(x)
        expected = 0 if arm == "history3" else 4
        assert handler.denoises == expected * len(x)
        delta = float((cached - live).abs().max())
        goal = physical(truth)
        drift = abs(float((live - goal).square().mean() / (cached - goal).square().mean()) - 1)
        assert delta < .001 and drift < .004, (arm, delta, drift)
        elapsed = timed(handler, x)
        assert handler.denoises == expected
        return dict(arm=arm, denoises=expected, windows=len(x), maximum_field_difference=delta,
                    mse_drift=drift, A100_ms=elapsed)

    with patch.object(Native, "__init__", denied), patch.object(Native, "__call__", denied):
        out = [measure(ActionIssue(fit, "history3"))]
    for arm in ARMS[1:]:
        out.append(measure(ActionIssue(fit, arm)))
    pd.DataFrame(out).to_csv(HERE / "learned_action" / "issue_audit.csv", index=False)
    (HERE / "learned_action" / "issue_audit_receipt.json").write_text(json.dumps(dict(
        history_native_constructor_and_forward_denied=True, evaluation_windows=len(x),
        frame_shape=[2, 20, 32, 64], no_deployment_truth=True,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
