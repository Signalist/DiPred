"""Measure the exact output-space ceiling of a coarse projected velocity decoder."""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from fit_actual_predictors import input_bundle
from fit_episode import strategy
from fit_horizon_state import save_receipt
from fit_joint_risk import HISTORY_FITS, NATIVE_FITS
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_predictor_span import ROOT as SPAN, project
from fit_residual_coordinates import coefficients
from fit_signed_state import inputs
from hidden_cache import HiddenArchive, RECORD
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
ARMS = ("frozen", "projected_original_grid", "projected_fine_grid", "projected_full_grid", "free_original_grid")
SIZES = ((8, 16), (16, 32))
ITERATIONS = 120


def pool(x):
    return F.avg_pool2d(x, 4)


def broadcast(x):
    return x.repeat_interleave(4, dim=-2).repeat_interleave(4, dim=-1)


def normalize(x):
    energy = pool(x.square().sum(dim=1, keepdim=True))
    reciprocal = torch.where(energy > 1e-12, energy.clamp_min(1e-12).rsqrt(), 0)
    return x * broadcast(reciprocal)


def remove(x, basis):
    return x - basis * broadcast(pool((x*basis).sum(dim=1, keepdim=True)))


def frame_project(d1, d2):
    a = normalize(d1)
    b = normalize(remove(d2, a))

    def apply(x):
        return remove(remove(x, a), b)

    return apply


def dot(a, b):
    return (a*b).sum((1, 2, 3), keepdim=True)


def interpolate(value, size):
    return F.interpolate(value, size=size, mode="bilinear", align_corners=False)


def transpose(value, size):
    native = list(value.shape[-2:])
    return torch.ops.aten.upsample_bilinear2d_backward(
        value, native, [*value.shape[:2], *size], False, None, None
    )


def solve(residual, update_space, shape):
    full_shape = residual.shape[-2:]
    rhs = transpose(update_space(residual), shape)
    estimate = torch.zeros_like(rhs)
    error = rhs.clone()
    direction = error.clone()
    radius = dot(error, error)
    initial = radius.clamp_min(1e-24)
    for _ in range(ITERATIONS):
        field = update_space(interpolate(direction, full_shape))
        image = transpose(field, shape)
        alpha = torch.where(radius > 1e-20*initial, radius / dot(direction, image).clamp_min(1e-48), 0)
        estimate += alpha*direction
        error -= alpha*image
        next_radius = dot(error, error)
        direction = error + direction*(next_radius/radius.clamp_min(1e-48))
        radius = next_radius
    value = update_space(interpolate(estimate, full_shape))
    defect = transpose(update_space(residual-value), shape)
    error_norm = dot(defect, defect).sqrt() / initial.sqrt()
    return value, error_norm.flatten()


def as_frames(x):
    return x.transpose(1, 2).flatten(0, 1).double()


def issue_ceiling(residual, d1, d2, verify):
    n, t = len(residual), residual.shape[2]
    r, d, q = (as_frames(k) for k in (residual, d1, d2))
    proj = frame_project(d, q)
    current, defect0 = solve(r, proj, SIZES[0])
    finer, defect1 = solve(r, proj, SIZES[1])
    free, defect_free = solve(r, lambda x: x, SIZES[0])
    complete = proj(r)
    defects = torch.stack((defect0, defect1, defect_free), dim=1)
    assert defects.isfinite().all()
    assert defects.max() < .004
    if verify:
        rng = torch.Generator(device=r.device).manual_seed(103)
        low = torch.randn((4, 2, *SIZES[0]), device=r.device, dtype=r.dtype, generator=rng)
        full = torch.randn_like(r[:4])
        torch.testing.assert_close(dot(interpolate(low, r.shape[-2:]), full), dot(low, transpose(full, SIZES[0])),
                                   rtol=1e-10, atol=1e-10)
        expected = as_frames(project(residual.double(), d1.double(), d2.double()))
        torch.testing.assert_close(complete, expected, atol=1e-9, rtol=1e-8)
        # Both constrained interpolated spaces are subspaces of the full projected grid.
        a = dot(r-complete, r-complete)
        for field in (current, finer):
            b = dot(r-field, r-field)
            assert ((b >= a-1e-11) & (b <= dot(r, r)+1e-11)).all()
    fields = (torch.zeros_like(r), current, finer, complete, free)
    return tuple(z.unflatten(0, (n, t)).transpose(1, 2).float() for z in fields), defects.unflatten(0, (n, t))


def scoped(panel, ids, tag):
    data = panel.data
    view = {**data, "rows": data["rows"].iloc[ids].reset_index(drop=True),
            "y": data["y"][ids], "x": data["x"][ids]}
    return replace(panel, scope=tag, data=view, direct=panel.direct[ids], initial=panel.initial[ids],
                   score=inputs(data, ids))


def run(smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    root = ROOT / "ceiling"
    definition = root / "definition.json"
    ident = dict(code=sha_file(__file__), protocol=sha_file(ROOT/"PROTOCOL.md"),
                 native=sha_file(RECORD/"receipt.json"), source=bank.provenance,
                 projected_head=sha_file(SPAN/"42_480"/"receipt.json"),
                 sizes=[list(x) for x in SIZES], iterations=ITERATIONS,
                 truth_assisted=True, arms=list(ARMS))
    if not smoke:
        root.mkdir(exist_ok=True)
        if not definition.exists():
            write(definition, ident)
        assert read_json(definition) == ident
    rows, convergence = [], []
    for fold in range(len(FOLDS)):
        real, _, targets, match, _, cutoff, *_ = bank.fold(fold)
        base, proxy = strategy("measured", fold, 42, cutoff)
        experts = [load(path/str(fold)/"pair_mse", 960) for path in (NATIVE_FITS, HISTORY_FITS)]
        coeff = coefficients(fold)
        ids = matched_ids(match, len(real.data["rows"]))["measured"]
        cases = [(scoped(real, ids, f"source_fold_{fold}"),
                  input_bundle(real, ids, archive, base, proxy, experts, coeff, fold))]
        if not smoke:
            cases += [(p, input_bundle(p, slice(None), archive, base, proxy, experts, coeff)) for p in targets]
        for panel, data in cases:
            y, v = panel.data["y"], data.centers[:, 0]
            shape = torch.arange(min(2, len(v)) if smoke else len(v))
            scores = {name: [] for name in ARMS}
            notes = []
            for ids0 in shape.split(8):
                correction, report = issue_ceiling(y[ids0]-v[ids0], data.direction[ids0],
                                                   data.native[ids0]-data.centers[ids0,1], verify=smoke)
                for arm, field in zip(ARMS, correction):
                    scores[arm].append((v[ids0]+field).cpu())
                notes.append(report.cpu())
            values = torch.cat(notes).amax(dim=1)
            if smoke:
                print("Real residuals passed adjoint, projector and solver checks", values.max().item(), flush=True)
                return
            for item, value in zip(panel.data["rows"][["file", "group", "boundary", "rate"]].to_dict("records"), values):
                convergence.append(dict(**item, scope=panel.scope, fold=fold, original=value[0].item(),
                                        fine=value[1].item(), free=value[2].item()))
            for arm, points in scores.items():
                records(rows, panel, fold, arm, 0, 42, torch.cat(points))
            print(f"Fold {fold} {panel.scope} solved", flush=True)
    lead = with_columns(pd.DataFrame(rows))
    keys = ["scope", "file", "boundary", "rate", "arm", "seed", "checkpoint"]
    assert not lead.duplicated(keys+["lead"]).any() and lead.groupby(keys).lead.nunique().eq(20).all()
    lead.to_csv(root/"physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(convergence).to_csv(root/"convergence.csv.gz", index=False, compression=GZIP)
    save_receipt(root, "receipt.json", definition=sha_file(definition), updates=0, truth_assisted=True,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        run(args.smoke)
