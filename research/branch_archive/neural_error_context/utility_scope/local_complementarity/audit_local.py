"""Audit one-issue parity, local shape and chronological dependence on real windows."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from audit_history import real_samples
from fit_local import SCREEN, data_step
from history_basis import native_defaults
from issue_local import LocalIssue
from local_data import HERE, inputs, load_pool


@torch.inference_mode()
def speed(issue, x):
    mats = []
    for _ in range(4):
        torch.cuda.synchronize()
        t = time.monotonic()
        out = issue(x[:1])
        torch.cuda.synchronize()
        mats.append((time.monotonic() - t) * 1000)
    assert out.shape == (1, 2, 20, 32, 64) and out.isfinite().all()
    assert issue.denoises == 4
    return np.median(mats[1:])


@torch.inference_mode()
def test_role(model, role, ids):
    pack, rows, _ = load_pool((role,))
    x, native, error = (pack[k][ids] for k in ("x", "native", "error"))
    f, s, h, combo, y = data_step(pack, ids, "local_dynamic")
    z = native.clone()
    z[:, :, 10:] -= .11
    f2, s2 = inputs(x, h, combo, z, error)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        orig, a, pair, free, _ = model.model(f, s, h, combo)
        changed = model.model(f2, s2, h, combo)[0]
        withdrawn = model.model(*inputs(x, h, combo, h, error), h, combo)[0]
    assert torch.equal(orig[:, :, :10], changed[:, :, :10])
    present = model(x)
    assert model.denoises == 4 * len(x)
    shift = float((present - orig).abs().max())
    drift = abs(float((present - y).square().mean() / (orig - y).square().mean()) - 1.)
    assert shift < .003 and drift < .004, (role, shift, drift)
    oriented = float((pair * free).mean((1, 2, 3, 4)).abs().max())
    assert oriented < 1e-8
    rms = float((orig - withdrawn).square().mean().sqrt())
    assert rms > 0
    return dict(role=role, windows=len(x), denoises=4, max_field_difference=shift, relative_mse_drift=drift,
                direct_native_input_intervention_rms=rms, free_pair_dot=oriented, a100_ms=speed(model, x))


def main(root):
    native_defaults()
    sim, _ = real_samples()
    issue = LocalIssue(root, "local_dynamic")
    rows = [test_role(issue, "sim_validation", sim), test_role(issue, "source_selection", list(range(4)))]
    audit = (HERE if root == SCREEN else root) / "issue_audit.csv"
    pd.DataFrame(rows).to_csv(audit, index=False)
    audit.with_suffix(".json").write_text(json.dumps(dict(
        one_native_trajectory=True, denoises_per_sample=4, causal_change_preserves_first_10=True,
        pure_input_future_label_absent=True, sample_shape=[2, 20, 32, 64],
        same_weight_intervention_replaces_only_direct_native_tensor_and_preserves_native_in_combo=True,
    ), indent=2) + "\n")
    print("Verified physical replay on 12 real windows, causal prefix and free correction orthogonality.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=SCREEN)
    main(p.parse_args().output.resolve())
