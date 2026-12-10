"""Test whether hindsight phase utility survives spatial or temporal sharing."""

from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file
from audit_direction import time_derivative
from data_band import MatchedWindows
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive
from intersection import SIDE, field, orthogonal, patches, unit
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase_coherence"
PRIOR = ROOT.parent / "bidirectional_observed_error" / "attribution"
ANCHOR = "issued_experts"
BLOCKS = ((20, 0), (5, 0), (1, 0), (5, 16), (1, 16), (5, 4), (1, 4))


def tangents(point, data):
    first = unit(patches(data.direction).double())
    second = patches(data.native - data.centers[:, 1]).double()
    second = unit(second - (second * first).sum(-1, keepdim=True) * first)
    span = torch.stack((first, second), dim=3)
    tangent = orthogonal(patches(time_derivative(point)).double(), span)
    forward = unit(tangent)
    a, b = tangent.chunk(2, dim=-1)
    rotated = orthogonal(torch.cat((-b, a), dim=-1), span)
    rotated -= (rotated * forward).sum(-1, keepdim=True) * forward
    size = rotated.norm(dim=-1, keepdim=True)
    rotated = torch.where(size > 1e-12,
                          rotated / size.clamp_min(1e-12) * tangent.norm(dim=-1, keepdim=True), 0)
    valid = rotated.square().sum(-1) > 0
    defect = (rotated.square().sum(-1) - tangent.square().sum(-1)).abs()
    assert defect[valid].max() < 3e-14
    return tangent, rotated


def moments(rhs, direction, height, width):
    shape = (len(rhs), height // SIDE, width // SIDE, 20)
    a = (rhs * direction).sum(-1).reshape(shape).permute(0, 3, 1, 2)
    energy = direction.square().sum(-1).reshape(shape).permute(0, 3, 1, 2)
    return torch.stack((a, energy), dim=1)


def pool(matrices, step, side):
    height, width = matrices.shape[-2:]
    spatial = (height, width) if side == 0 else (side // SIDE, side // SIDE)
    shape = (step, *spatial)
    assert all(n % k == 0 for n, k in zip(matrices.shape[2:], shape))
    return F.avg_pool3d(matrices, shape, divisor_override=1), shape


def coefficient(matrices):
    inner, energy = matrices.unbind(1)
    return torch.where(energy > 1e-12, (inner / energy.clamp_min(1e-12)).clamp(-.5, .5), 0)


def update(point, direction, factors, block):
    t, h, w = block
    factors = factors.repeat_interleave(t, 1).repeat_interleave(h, 2).repeat_interleave(w, 3)
    flat = factors.permute(0, 2, 3, 1).reshape(direction.shape[:-1])
    return point + field(direction * flat[..., None], point)


def characterize(point, data, target):
    directions = tangents(point, data)
    rhs = patches(target - point).double()
    outputs = {}
    for name, direction in zip(("phase", "rotated"), directions):
        matrices = moments(rhs, direction, *point.shape[-2:])
        for step, side in BLOCKS:
            aggregated, block = pool(matrices, step, side)
            outputs[f"{name}_t{step}_s{side}"] = update(point, direction, coefficient(aggregated), block)
        for side in (0, 16, 4):
            aggregated, block = pool(matrices, 1, side)
            for past in (1, 4):
                total = aggregated.cumsum(2)
                padded = F.pad(total, (0, 0, 0, 0, past + 1, 0))
                previous = padded[:, :, past:past+20] - padded[:, :, :20]
                assert previous[:, :, 0].abs().max() == 0
                outputs[f"{name}_previous{past}_s{side}"] = update(
                    point, direction, coefficient(previous), block)
    return outputs


@torch.inference_mode()
def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    schedule, basis, experts = map(verify, (COVERAGE, BASIS, EXPERTS))
    raw = []
    for fold in range(len(FOLDS)):
        _, _, _, items = batches(bank, archive, fold, schedule, basis, experts)
        for panel, item, point in items:
            if panel.scope != "measured_original":
                continue
            records(raw, panel, fold, ANCHOR, 0, 42, point.cpu())
            outputs = characterize(point, item.base.fine.data, panel.data["y"])
            for name, field_ in outputs.items():
                records(raw, panel, fold, name, 0, 42, field_.cpu())
        print(f"Fold {fold} real phase-resolution diagnostic complete", flush=True)
    table = with_columns(pd.DataFrame(raw))
    reference = checked(PRIOR, "physical_leads.csv.gz")
    reference = reference[reference.scope.eq("measured_original")]
    anchor_parity(table, reference, ANCHOR, ANCHOR)
    anchor_parity(table, reference, "phase_t1_s4", "outside_span_clock_direction_half_step_oracle")
    compared = sorted(set(table.arm) - {ANCHOR})
    matches = [(arm, ANCHOR) for arm in compared]
    matches.extend((arm, arm.replace("phase_", "rotated_")) for arm in compared if arm.startswith("phase_"))
    scores = fit_scores(table, matches, [0])
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    scores.to_csv(OUT / "paired.csv", index=False)
    save_receipt(OUT, "receipt.json", code=sha_file(Path(__file__)),
                 previous=sha_file(PRIOR / "receipt.json"), data=bank.provenance,
                 bounds_frames=[-.5, .5], block_sizes=BLOCKS,
                 truth_assisted=True, fitted_parameters=0, updates=0,
                 new_native_denoises=0, new_confirmation_opened=0)
    print(scores.query("view=='full' and metric=='mse' and rate==0 and reference==@ANCHOR")
          [["arm", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
