"""Measure observed curvature and the residual alignment of an issued Native contrast."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from spectral_phase_data import load
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diagnostic"
DIMS = (1, 2, 3, 4)


def dynamic(x):
    return x - x.mean(dim=2, keepdim=True)


def energy(a):
    return a.square().mean(DIMS)


def restrict(x):
    return F.avg_pool3d(x, (1, 4, 4))


def lift(x):
    return x.repeat_interleave(4, dim=3).repeat_interleave(4, dim=4)


def observed(x):
    curvature = x[:, :, 1:-1] - .5 * (x[:, :, :-2] + x[:, :, 2:])
    motion = .5 * (x[:, :, 2:] - x[:, :, :-2])
    high = energy(curvature - lift(restrict(curvature)))
    low = energy(restrict(curvature))
    travel = energy(restrict(motion))
    return [high, low, travel, high / (high + low).clamp_min(1e-15), high / travel.clamp_min(1e-15)]


def remove(x, direction):
    norm = energy(direction)
    return x - ((x * direction).mean(DIMS) / norm.clamp_min(1e-15))[:, None, None, None, None] * direction


def score(data, domain):
    rows = pd.DataFrame(data.rows)
    rate = torch.as_tensor(rows.rate.to_numpy(), device=data.x.device)
    common = torch.where((rate == 1)[:, None, None, None, None], data.x[:, :, 1::2], data.x[:, :, -10:])
    view = observed(common)
    base = data.base if domain == "measured" else data.refs["full"].cuda()
    hist = data.pure
    first = dynamic(hist - base)
    second = remove(dynamic(data.x[:, :, -1:] - base), first)
    contrast = remove(remove(dynamic(data.native - base), first), second)
    residual = dynamic(data.target - base)
    contrast = contrast / energy(contrast).sqrt().clamp_min(1e-12)[:, None, None, None, None]
    bogus = contrast.roll(8, dims=4)
    values = torch.stack([*view, energy(residual), (residual * contrast).mean(DIMS),
                          (residual * bogus).mean(DIMS)], dim=1)
    table = pd.DataFrame(values.cpu().numpy(), columns=["fine_curvature", "coarse_curvature", "motion_energy",
                         "fine_fraction", "fine_relative_motion", "residual_dynamic_mse", "signed_alignment", "shifted_alignment"])
    table["signed_cosine"] = table.signed_alignment / np.sqrt(table.residual_dynamic_mse)
    table["shifted_cosine"] = table.shifted_alignment / np.sqrt(table.residual_dynamic_mse)
    table["modality"] = domain
    return pd.concat((rows[["file", "group", "boundary", "rate"]], table), axis=1)


def correlations(frame):
    out = []
    for (domain, rate), q in frame.groupby(["modality", "rate"]):
        files = q.groupby(["file", "group"]).mean(numeric_only=True)
        for name in ("fine_fraction", "fine_relative_motion"):
            for target in ("signed_cosine", "shifted_cosine"):
                ranked = files[[name, target, "motion_energy"]].rank()
                a = ranked[name].to_numpy()
                b = ranked[target].to_numpy()
                adjustment = np.column_stack((np.ones(len(files)), ranked.motion_energy))
                ra = a - adjustment @ np.linalg.lstsq(adjustment, a, rcond=None)[0]
                rb = b - adjustment @ np.linalg.lstsq(adjustment, b, rcond=None)[0]
                out.append(dict(modality=domain, rate=rate, feature=name, target=target, files=len(files),
                                spearman=np.corrcoef(a, b)[0, 1], motion_adjusted=np.corrcoef(ra, rb)[0, 1]))
    return pd.DataFrame(out)


@torch.inference_mode()
def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    panels, inputs = load()
    result = pd.concat([score(values, role) for role, values in panels.items()], ignore_index=True)
    features = ["fine_curvature", "coarse_curvature", "motion_energy", "fine_fraction", "fine_relative_motion"]
    dif = result.pivot(index=["modality", "file", "boundary"], columns="rate", values=features)
    np.testing.assert_allclose(dif.xs(1, axis=1, level=1), dif.xs(2, axis=1, level=1), rtol=5e-7, atol=1e-10)
    cols = ["modality", "rate", "file"]
    fields = [*features, "signed_cosine", "shifted_cosine"]
    summaries = result.groupby(cols)[fields].mean().groupby(level=[0, 1]).mean().reset_index()
    result.to_csv(OUT / "windows.csv", index=False)
    summaries.to_csv(OUT / "absolute.csv", index=False)
    stats = correlations(result)
    stats.to_csv(OUT / "correlations.csv", index=False)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), protocol=sha_file(ROOT / "PROTOCOL.md"),
          inputs=inputs, rows=len(result), new_native_denoises=0, new_confirmation_opened=0,
          products={g.name: sha_file(g) for g in OUT.glob("*.csv")}))
    print(summaries.to_string(index=False), flush=True)
    print(stats.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
