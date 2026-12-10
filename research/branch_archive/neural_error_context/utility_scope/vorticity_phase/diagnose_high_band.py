"""Measure correction alignment, energy, and an unavailable magnitude optimum."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_probe import targets
from fit_vorticity import coefficients
from kinematics_data import device, digest, physical
from readout_data import frozen_state
from score_vorticity import read_head
from vorticity_condition import HERE, feature_identity, records


ARM = "paired_phase"
SCOPE = "cylinder_high"


def segments(rate):
    return {
        "all": np.arange(1, 21),
        "shared": np.arange(2, 21, 2) if rate == 1 else np.arange(1, 11),
        "nonshared": np.arange(1, 21, 2) if rate == 1 else np.arange(11, 21),
    }


def least_squares_excess(residual, basis):
    gram = basis.mT @ basis
    target = (basis.mT @ residual.unsqueeze(-1))
    weights = torch.linalg.pinv(gram, hermitian=True, rtol=1.e-9) @ target
    return -(weights * target).sum()


def bounded_excess(residual, basis, local_bound):
    gram = basis.mT @ basis
    target = basis.mT @ residual.unsqueeze(-1)
    step = torch.linalg.eigvalsh(gram)[..., -1, None, None].clamp_min(1.e-12).reciprocal()
    limit = local_bound[..., None, None]
    weights = torch.zeros_like(target)
    for _ in range(180):
        weights = (weights - step * (gram @ weights - target)).clamp(-limit, limit)
    return (weights * (gram @ weights - 2 * target)).sum()


def oracle_errors(residual, axes, knots, local_bound):
    """Use future truth for a per-cell optimum with or without time-knot sharing."""
    points = residual.shape[-1]
    by_lead = least_squares_excess(residual, axes)
    spline = (axes[..., None] * knots[..., None, None, :]).flatten(-2)
    spline = spline.permute(1, 2, 0, 3, 4).flatten(2, 3)
    target = residual.permute(1, 2, 0, 3).flatten(2)
    linked = least_squares_excess(target, spline)
    bounded = bounded_excess(target, spline, local_bound)
    n = residual.numel()
    assert points == 128
    frozen = residual.square().mean()
    return tuple(float(frozen + gain / n) for gain in (bounded, linked, by_lead))


@torch.inference_mode()
def diagnose():
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    role = "sim_validation"
    net, w = read_head(HERE / "screen" / f"{SCOPE}_42", ARM)
    outputs = []
    for rows, base, truth, scale, (u, v), context, knots, features in records(role, frozen_state()):
        keep = targets(pd.DataFrame(rows), SCOPE)
        if not keep.any():
            continue
        z = coefficients(net, context, features[ARM], scale, knots)
        residual = physical(truth - base)
        delta = physical(z[..., 0, None] * u + z[..., 1, None] * v)
        dot = (residual * delta).mean((1, 3, 4)).cpu().numpy()
        energy = delta.square().mean((1, 3, 4)).cpu().numpy()
        risk = residual.square().mean((1, 3, 4)).cpu().numpy()
        for i in np.flatnonzero(keep):
            for label, leads in segments(rows[i]["rate"]).items():
                idx = leads - 1
                m, d, e = [float(x[i, idx].mean()) for x in (risk, dot, energy)]
                oracle_scale = max(0., d / max(e, 1e-14))
                axes = torch.stack((u[i, idx], v[i, idx]), -1).double()
                bounded, linked, independent = oracle_errors(
                    (truth - base)[i, idx].double(), axes, knots[idx].double(), scale[i].double()
                )
                magnitude = m + oracle_scale ** 2 * e - 2 * oracle_scale * d
                assert independent <= linked + 1e-10 and linked <= magnitude + 1e-9
                assert linked <= bounded + 1e-10 and bounded <= m + 1e-9
                outputs.append(dict(rows[i], segment=label, frozen=m, energy=e, alignment=d,
                                    issued=m + e - 2 * d, oracle_scale=oracle_scale,
                                    magnitude_oracle=magnitude, bounded_knot_oracle=bounded, knot_oracle=linked,
                                    unconstrained_time_oracle=independent))
    table = pd.DataFrame(outputs)
    assert len(table) == 48 and table.file.nunique() == 2
    table.to_csv(HERE / "held_utility_windows.csv", index=False)
    columns = ["frozen", "energy", "alignment", "issued", "oracle_scale", "magnitude_oracle",
               "bounded_knot_oracle", "knot_oracle", "unconstrained_time_oracle"]
    means = table.groupby(["rate", "segment", "file"])[columns].mean().groupby(level=[0, 1]).mean()
    means["issued_gain_pct"] = 100 * (1 - means.issued / means.frozen)
    means["oracle_gain_pct"] = 100 * (1 - means.magnitude_oracle / means.frozen)
    means["bounded_knot_gain_pct"] = 100 * (1 - means.bounded_knot_oracle / means.frozen)
    means["knot_gain_pct"] = 100 * (1 - means.knot_oracle / means.frozen)
    means["independent_lead_gain_pct"] = 100 * (1 - means.unconstrained_time_oracle / means.frozen)
    means.to_csv(HERE / "held_utility_summary.csv")
    (HERE / "held_utility_identity.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), weight=w, source=feature_identity(role),
        native_calls=0, truth_diagnostic_only=True,
    ), indent=2) + "\n")
    print(means)


if __name__ == "__main__":
    diagnose()
