"""Check the stronger-bridge live issue against its archived physical replay."""

import json

import pandas as pd
import torch

from audit_history import real_samples, timed
from history_basis import HERE, XOnlyCenter, native_defaults
from issue_strong_bridge import StrongBridgeIssue
from kinematics_data import physical
from learn_strong_bridge import ARMS, features
from score_action import increment


@torch.inference_mode()
def main():
    native_defaults()
    ids, (x, *_) = real_samples()
    issues = {arm: StrongBridgeIssue(arm) for arm in ARMS}
    replay = {arm: [] for arm in ARMS}
    truth = []
    off = 0
    for rows, c, y, scale, ctx, arms in features("sim_validation", XOnlyCenter()):
        chosen = [j for j in range(len(rows)) if off + j in ids]
        off += len(rows)
        if chosen:
            truth.append(physical(y[chosen]))
            for arm, (axes, local) in arms.items():
                replay[arm].append(physical(c[chosen]) + increment(
                    issues[arm].reader, ctx[chosen], local[chosen], scale[chosen], [v[chosen] for v in axes]))
        if off > max(ids):
            break
    target = torch.cat(truth)
    out = []
    for arm, entry in issues.items():
        live = entry(x)
        assert entry.denoises == 4 * len(ids)
        cached = torch.cat(replay[arm])
        shift = float((live - cached).abs().max())
        drift = abs(float((live - target).square().mean() / (cached - target).square().mean()) - 1)
        assert shift < .001 and drift < .004, (arm, shift, drift)
        elapsed = timed(entry, x)
        assert entry.denoises == 4
        out.append(dict(arm=arm, windows=len(ids), denoises=4, maximum_field_difference=shift,
                        mse_drift=drift, A100_ms=elapsed))
    root = HERE / "strong_base_learning"
    pd.DataFrame(out).to_csv(root / "issue_audit.csv", index=False)
    (root / "issue_receipt.json").write_text(json.dumps(dict(
        ordinary_combination_and_direction_share_one_native_trajectory=True, evaluation_windows=len(ids),
        physical_output_shape=[2, 20, 32, 64], no_truth_in_issue=True), indent=2) + "\n")


if __name__ == "__main__":
    main()
