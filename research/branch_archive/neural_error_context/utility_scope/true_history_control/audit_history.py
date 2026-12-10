"""Audit identical centre inputs, native call boundaries and real issue latency."""

import json
from unittest.mock import patch
import time

import numpy as np
import pandas as pd
import torch

from cadence_data import Native
from direction_data import prepare, subsets
from history_basis import HERE, XOnlyCenter, native_defaults, prepare_pair
from issue_true_history import LegacyMaskedIssue, MatchedIssue
from kinematics_data import physical
from lead_data import fields as legacy_fields
from readout_data import frozen_state


def denied(*args, **kwargs):
    raise AssertionError("The history-only issue must not construct or run DiPred")


def real_samples():
    source = prepare("sim_validation")
    meta = [source["meta"][i] for i in subsets(source, "sim_validation")]
    map_ = {(v["domain"], v["file"], v["origin"], v["rate"]): idx for idx, v in enumerate(meta)}
    saved = []
    names = {"8906.h5", "9562.h5"}
    for rows, x, c, y, _, _, scale, (u, v), _, context, native, hist in prepare_pair("sim_validation", XOnlyCenter()):
        for i, r in enumerate(rows):
            if r["domain"] == "numerical_cylinder" and r["file"] in names:
                k = map_[tuple(r[v] for v in ("domain", "file", "origin", "rate"))]
                saved.append((k, x[i], c[i], y[i], scale[i], u[i], v[i], context[i], native[i], hist[i]))
        if len(saved) >= 8:
            break
    ids, *fields = zip(*saved[:8])
    return list(ids), tuple(torch.stack(g) for g in fields)


def legacy_samples(ids):
    keep = []
    start = 0
    state = frozen_state()
    for rows, c, y, scale, (u, v), (_, pure, _, only) in legacy_fields("sim_validation", state):
        keep.extend((c[j], y[j], scale[j], u[j], v[j], pure[j], only[j])
                    for j in range(len(rows)) if start + j in ids)
        start += len(rows)
        if len(keep) == len(ids):
            break
    return tuple(torch.stack(g) for g in zip(*keep))


def timed(handler, x):
    runs = []
    for i in range(4):
        torch.cuda.synchronize()
        now = time.monotonic()
        y = handler(x[:1])
        torch.cuda.synchronize()
        if i:
            runs.append((time.monotonic() - now) * 1000)
    assert y.isfinite().all() and y.shape == (1, 2, 20, 32, 64)
    return np.median(runs)


def measure(context, local, fields, handler, name, expected, x):
    c, truth, scale, u, v = fields
    z, _ = handler.readout(context, local, scale, 0)
    prior = physical(c + z[..., 0, None] * u + z[..., 1, None] * v)
    current = handler(x)
    assert handler.denoises == 8 * expected
    delta = float((current - prior).abs().max())
    truth = physical(truth)
    drift = abs(float((current - truth).square().mean() / (prior - truth).square().mean()) - 1)
    assert delta < .001 and drift < .004, (name, delta, drift)
    elapsed = timed(handler, x)
    assert handler.denoises == expected
    return dict(arm=name, denoises=expected, windows=len(x), maximum_field_difference=delta,
                mse_drift=drift, A100_ms=elapsed)


@torch.inference_mode()
def run():
    native_defaults()
    ids, (x, c, y, scale, u, v, context, native, hist) = real_samples()
    source = HERE / "screen" / "gap3_near"
    rows = []
    with patch.object(Native, "__init__", denied), patch.object(Native, "__call__", denied):
        handler = MatchedIssue(source / "history_query_42")
        rows.append(measure(context, hist, (c, y, scale, u, v), handler, "history_query", 0, x))
    handler = MatchedIssue(source / "native_query_42")
    rows.append(measure(context, native, (c, y, scale, u, v), handler, "native_query", 4, x))
    z, _ = handler.readout(context, native, scale, 0)
    x_only, _ = handler.readout(context, hist, scale, 0)
    rows[-1]["replaced_query_coefficient_rms"] = float((z - x_only).square().mean().sqrt())
    assert rows[-1]["replaced_query_coefficient_rms"] > 0
    *fields, pure, only = legacy_samples(ids)
    handler = LegacyMaskedIssue(source / "legacy_masked_42")
    rows.append(measure(pure, only, fields, handler, "legacy_masked", 4, x))
    pd.DataFrame(rows).to_csv(HERE / "issue_audit.csv", index=False)
    (HERE / "issue_audit_receipt.json").write_text(json.dumps(dict(
        history_native_constructor_and_forward_denied=True, issue_weights_gap=3, design="near",
    ), indent=2) + "\n")


if __name__ == "__main__":
    run()
