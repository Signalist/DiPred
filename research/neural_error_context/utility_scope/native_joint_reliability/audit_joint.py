"""Check online one-issue parity and the physical-time stage interventions."""

import json
import time

import numpy as np
import pandas as pd
import torch

from audit_history import real_samples
from direction_data import prepare, subsets
from history_basis import XOnlyCenter, native_defaults
from issue_joint import JointIssue
from joint_data import CENTRES, HERE, mismatch, windows
from kinematics_data import physical
from score_joint import output


@torch.inference_mode()
def timings(handler, x):
    vals = []
    for _ in range(4):
        torch.cuda.synchronize()
        start = time.monotonic()
        p = handler(x[:1])
        torch.cuda.synchronize()
        vals.append((time.monotonic() - start) * 1000.)
    assert p.shape == (1, 2, 20, 32, 64) and p.isfinite().all()
    assert handler.denoises == 4
    return float(np.median(vals[1:]))


@torch.inference_mode()
def test_replay(role, ids, x, models):
    wanted = set(ids)
    prediction = {name: [] for name in models}
    truth = []
    pos = 0
    for rows, y, scale, centres in windows(role, XOnlyCenter()):
        k = [i for i in range(len(rows)) if pos+i in wanted]
        pos += len(rows)
        if not k:
            continue
        truth.append(physical(y[k]))
        for centre, (base, ctx, local, values, axes) in centres.items():
            issue = models[centre]
            v = values["joint"][k]
            z, d = output(issue.readout, ctx[k], local[k], v, scale[k], tuple(a[k] for a in axes))
            prediction[centre].append(physical(base[k]) + d)
            future = v.clone()
            future[:, 10:] *= -0.73
            z2, _ = output(issue.readout, ctx[k], local[k], future, scale[k], tuple(a[k] for a in axes))
            assert torch.equal(z2[:, :10], z[:, :10])
            before = v[..., 10:]
            after = mismatch(before)
            assert torch.equal(before[:, :4], after[:, :4])
            for j in (4, 8, 12, 16):
                assert torch.equal(before[:, j:j+4].sort(dim=1).values,
                                   after[:, j:j+4].sort(dim=1).values)
        if pos > max(ids):
            break
    actual = torch.cat(truth)
    log = []
    for centre, handler in models.items():
        live = handler(x)
        assert handler.denoises == 4 * len(x)
        cached = torch.cat(prediction[centre])
        drift = abs(float((live - actual).square().mean() / (cached - actual).square().mean()) - 1.)
        shift = float((live - cached).abs().max())
        assert shift < .002 and drift < .004, (role, centre, shift, drift)
        entry = dict(role=role, centre=centre, windows=len(x), denoises=4, max_abs_field_difference=shift,
                     relative_mse_drift=drift, a100_ms=timings(handler, x))
        log.append(entry)
    return log


def main():
    native_defaults()
    ids, (x, *_) = real_samples()
    observed = prepare("source_selection")
    meta = subsets(observed, "source_selection")
    models = {name: JointIssue(HERE / "screen", "joint", name) for name in CENTRES}
    rows = (test_replay("sim_validation", ids, x, models) +
            test_replay("source_selection", list(range(4)), observed["x"][meta[:4]].cuda(), models))
    save = HERE / "issue_audit.csv"
    pd.DataFrame(rows).to_csv(save, index=False)
    save.with_suffix(".json").write_text(json.dumps(dict(
        calls_per_sample=4, runs_use_only_X_and_same_native_output=True,
        later_stage_slot_change_preserves_earlier_decoder_outputs=True,
        time_mismatch_preserves_marginals_within_each_four_lead_band=True,
        cold_issue_returns_physical_shape=[2,20,32,64],
    ), indent=2) + "\n")
    print("Checked 12 real windows per centre and the same-issue cue intervention.", flush=True)


if __name__ == "__main__":
    main()
