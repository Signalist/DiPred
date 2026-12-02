"""Test whether a previous spatial phase state predicts a new signed velocity error.

The measured state is an offline control. The available state uses only previous
published corrections. Both are decoded on the current window's single-draw carrier.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .residual_change import dataset
from .spatial_fourier_capacity import moments
from .spatial_fourier_residual import PATCH, R, analyze, band_masks, synthesize


TAG = "spatial_fourier_state"
SIDE = 8
ARMS = {
    "current": [0, 1],
    "available_amplitude": [0, 1, 2],
    "available_phase": [0, 1, 2, 3],
    "measured_amplitude": [0, 1, 4],
    "measured_phase": [0, 1, 4, 5],
    "measured_reversed_phase": [0, 1, 6, 7],
}


def directions(fields):
    z = analyze(fields)
    low = z * band_masks(z)[0]
    h = low.new_full((PATCH//2+1,), -1j)
    h[0] = h[-1] = 0
    return synthesize(low), synthesize(low*h)


def project(amp, quad, value):
    a, b, c, d, e = moments(amp, quad, value, SIDE)
    ridge = .05*(a+c) + .00005
    a, c = a+ridge, c+ridge
    det = a*c - b.square()
    first = ((c*d-b*e)/det).clamp(-1, 1)
    second = ((a*e-b*d)/det).clamp(-1, 1)
    return [x.repeat_interleave(SIDE, -2).repeat_interleave(SIDE, -1).unsqueeze(2) for x in (first, second)]


def oscillation(value):
    return value - value.mean(2, keepdim=True)


@torch.inference_mode()
def collect(seed, role):
    data = dataset(seed, role)
    case_data = data["config"]["episodes"]
    correction = data["x"][:, :, 4:6]
    raw_error = data["e"] + correction
    rows, matrices = [], []
    for ids in torch.arange(len(correction), device="cuda").split(12):
        # Keep the native and issued histories fixed when changing only the previous-state input.
        values = data["x"][ids, :, 2:4].flatten(0, 1)
        amp, quad = [v.unflatten(0, (len(ids), 10)) for v in directions(values)]
        for j in range(1, 10):
            u, v = amp[:, j], quad[:, j]
            state = [project(amp[:, j-1], quad[:, j-1], previous[ids, j-1])
                     for previous in (correction, raw_error)]
            col = [u, v, state[0][0]*u, state[0][1]*v, state[1][0]*u, state[1][1]*v,
                   state[1][0].flip(-1)*u, state[1][1].flip(-1)*v]
            # This main diagnostic predicts the error in the actual released field. The
            # change target measures the raw-residual innovation at the same segment index.
            target = data["e"][ids, j]
            change = raw_error[ids, j]-raw_error[ids, j-1]
            for part, fields, outcome in (("residual", col, target), ("wave", list(map(oscillation, col)), oscillation(target)),
                                          ("raw_change", col, change)):
                # Keep the two velocity components distinct. Each fit can use a different amplitude per component.
                z = torch.stack(fields + [outcome], dim=2).flatten(3).double()
                matrices.append(((z @ z.mT) / z.shape[-1]).cpu().numpy())
                full = data["mse"][ids, j].tolist()
                for i, b in zip(ids.tolist(), full):
                    file, origin, re = case_data[i]
                    rows.append(dict(seed=seed, role=role, file=file, origin=origin, condition=re, t=20*j,
                                     kind=part, baseline=b))
    return pd.DataFrame(rows), np.concatenate(matrices)


def fit(fit_rows, fit_grams, dev_rows, dev_grams):
    result = []
    for part in ("residual", "wave", "raw_change"):
        source = fit_rows[fit_rows.kind == part]
        weight = 1 / (source.groupby("file").file.transform("size") *
                      source.groupby("condition").file.transform("nunique") * source.condition.nunique())
        system = np.einsum("i,icjk->cjk", weight.to_numpy(), fit_grams[source.index])
        for name, indices in ARMS.items():
            z = system[:, indices, :][:, :, indices]
            shrinkage = np.maximum(z.diagonal(axis1=-2, axis2=-1), .000001)
            coef = np.linalg.solve(z + .05*shrinkage[:, :, None]*np.eye(len(indices)),
                                   system[:, indices, -1:])[:, :, 0]
            for rows, grams in ((fit_rows, fit_grams), (dev_rows, dev_grams)):
                group = rows[rows.kind == part]
                values = grams[group.index]
                cross = np.einsum("cf,ncf->n", coef, values[:, :, indices, -1]) / 2
                power = np.einsum("cf,ncfg,cg->n", coef, values[:, :, indices, :][:, :, :, indices], coef) / 2
                result.append(group.assign(arm=name, reduction=2*cross-power, target=values[:, :, -1, -1].mean(1)))
    return pd.concat(result, ignore_index=True)


def summarize(data):
    report = []
    for (seed, role, kind, arm), group in data.groupby(["seed", "role", "kind", "arm"]):
        levels = (group.groupby(["condition", "file"])[["baseline", "reduction", "target"]].mean()
                       .groupby(level=0).mean())
        for re, v in [("equal_Re", levels.mean()), *levels.iterrows()]:
            report.append(dict(seed=seed, role=role, kind=kind, arm=arm, condition=re,
                               baseline_pp=100*v.reduction/v.baseline, target_explained_pct=100*v.reduction/v.target))
    table = pd.DataFrame(report)
    table.to_csv(R / f"{TAG}_summary.csv", index=False)
    print(table.query('role == "dev" and condition == "equal_Re"').round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    from reliability.backbone import configure
    configure()
    result = pd.concat([fit(*collect(seed, "fit"), *collect(seed, "dev")) for seed in (42, 7)])
    result.to_csv(R / f"{TAG}_files.csv.gz", index=False)
    summarize(result)
