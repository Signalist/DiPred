"""Measure offline overlap of the prescribed geometry with real future errors."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from error_type_model import ANCHORS, contrast_axes
from fit_error_types import SCREEN, tensors
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool
from readout_data import VALID


def cells(field, group, tile):
    n, c, t, h, w = field.shape
    ph, pw = tile
    f = field.reshape(n, c, t//group, group, h//ph, ph, w//pw, pw)
    return f.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4)


def projection(axes, error, group, tile):
    residual = cells(error, group, tile).double()
    a = torch.stack([cells(v, group, tile) for v in axes], -2).double()
    power = a.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-10)
    unit = a / power
    gram = unit @ unit.transpose(-2, -1)
    rhs = unit @ residual.unsqueeze(-1)
    coefficient = torch.linalg.pinv(gram, rtol=1e-7, hermitian=True) @ rhs
    estimate = (unit.transpose(-2, -1) @ coefficient).squeeze(-1)
    loss = (residual - estimate).square().flatten(1).mean(-1)
    assert (loss <= residual.square().flatten(1).mean(-1) + 1e-10).all()
    return loss.tolist(), (coefficient / power).abs().flatten(1).mean(-1).tolist()


@torch.inference_mode()
def main(a):
    device()
    native_defaults()
    pool, table, identity = load_pool(VALID)
    rows = []
    for start in range(0, len(table), 12):
        sl = slice(start, start+12)
        x, h, combo, q, y = tensors(pool, sl)
        for anchor, center in zip(ANCHORS, (h, combo)):
            error = y - center
            raw_axes = contrast_axes(center, x, x.new_ones(len(x)))
            target = [dict(r, anchor=anchor) for r in table.iloc[sl].to_dict("records")]
            scores = error.square().mean((1, 2, 3, 4)).tolist()
            for lead_block, tile in ((20, (32, 64)), (5, (8, 16))):
                tag = "window" if lead_block == 20 else "local5"
                for mode, directions in (
                    ("aligned_axes", raw_axes),
                    ("translated_axes", [v.roll((8, -16), dims=(-2, -1)) for v in raw_axes]),
                    ("candidate_disagreement", (q-center, (combo if anchor == "strong_history" else h)-center)),
                ):
                    mse, magnitude = projection(directions, error, lead_block, tile)
                    rows.extend(dict(row, resolution=tag, arm=mode, mse=m, coefficient_abs_mean=c,
                                     fixed_mse=f) for row, m, c, f in zip(target, mse, magnitude, scores))
    out = pd.DataFrame(rows)
    assert len(out) == 4464
    out.to_csv(a.output / "oracle_windows.csv.gz", index=False)
    result = []
    for (a_name, res, domain), part in out.groupby(["anchor", "resolution", "domain"]):
        z = part[part.arm.eq("aligned_axes")].assign(arm="fixed", mse=lambda p: p.fixed_mse)
        compared = pd.concat((part, z), ignore_index=True)
        for method in part.arm.unique():
            for ref in ("fixed", "translated_axes"):
                if method != ref:
                    result.append(dict(anchor=a_name, resolution=res, domain=domain, arm=method, reference=ref,
                                       **paired(compared, "mse", "arm", method, ref)))
    pd.DataFrame(result).to_csv(a.output / "oracle_paired.csv", index=False)
    (a.output / "oracle_receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), truth_for_diagnostic_only=True, windows=len(table), rows=len(out),
        data=identity, native_calls=0,
    ), indent=2) + "\n")
    print("Computed predeclared offline distortion overlap on", len(table), "real forecast windows.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=SCREEN)
    main(p.parse_args())
