"""Measure the offline correction reach of physical stress divergence."""

from fit_flux import BASE, DRIVEN, ROOT, evaluation_inputs

import json

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from edge_state import expand
from episode_model import coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from flux_context import moment, stress
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive
from issue_released import REGISTER as NUMERIC_REGISTRATION
from physical_fields import KEYS, MEASURED, SCOPES, geometry
from physical_scores import fit_scores
from regime_data import HISTORY
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "direction_audit"
FOCAL = "native_subfilter"
ARMS = (FOCAL, "history_subfilter", "native_resolved", "time_reversed_subfilter")


def divergence(tau, dx, dy):
    trace, normal, shear = tau.unbind(1)
    a, b = trace + normal, trace - normal

    def derivative_x(u):
        return (u[..., 1:-1, 2:] - u[..., 1:-1, :-2]) / (2*dx)

    def derivative_y(u):
        return (u[..., 2:, 1:-1] - u[..., :-2, 1:-1]) / (2*dy)

    field = torch.stack((derivative_x(a) + derivative_y(shear), derivative_x(shear) + derivative_y(b)), 1)
    return -F.pad(field, (1, 1, 1, 1))


def block(field):
    assert field.shape[1:] == (2, 20, 8, 16)
    return field.reshape(len(field), 2, 4, 5, 2, 4, 4, 4).permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4)


def ungroup(value):
    return value.reshape(len(value), 4, 2, 4, 2, 5, 4, 4).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(
        len(value), 2, 20, 8, 16)


def inner(a, b):
    return (a*b).sum(-1, keepdim=True)


def norm(value):
    return value.norm(dim=-1, keepdim=True)


def orthogonal(field, bases):
    for v in bases:
        field = field - inner(field, v) * v
    return field


def unit(value, tolerance):
    scale = norm(value)
    return torch.where(scale > tolerance, value / scale.clamp_min(tolerance), 0.)


def centered(field):
    return field - field.mean(2, keepdim=True)


def projections(data, refs, meta):
    # Registered grid axes have positive coordinate increments on both panels.
    dt = data.anchor.new_tensor(meta.actual_dt_s.to_numpy()).double()[:, None, None, None, None]
    dx = data.anchor.new_tensor(meta.dx_m.to_numpy()).double()[:, None, None, None] * 4
    dy = data.anchor.new_tensor(meta.dy_m.to_numpy()).double()[:, None, None, None] * 4
    b, h = (refs[name].double() for name in ("native", HISTORY))
    p = data.anchor.double()
    moves = [F.pad(centered(coarse(x-p))[..., 1:-1, 1:-1], (1, 1, 1, 1)) for x in (b,h)]
    bases = []
    for value in moves:
        bases.append(unit(orthogonal(block(value), bases), 1e-9))
    native = divergence(stress(b), dx, dy)
    source = dict(native_subfilter=native, history_subfilter=divergence(stress(h), dx, dy),
                  native_resolved=divergence(moment(coarse(b)), dx, dy), time_reversed_subfilter=native.flip(2))
    return {name: unit(orthogonal(block(centered(d * dt)), bases), 1e-10)
            for name, d in source.items()}


def score(panel, meta, data, basis, fold, raw, diagnostics):
    truth = panel.data["y"] - data.anchor
    tiles = block(coarse(truth.double()))
    records(raw, panel, fold, BASE, 0, 42, data.anchor.cpu())
    for name, direction in basis.items():
        coefficient = inner(tiles, direction)
        for rule, weight in (("signed", coefficient), ("positive", coefficient.clamp_min(0))):
            update = expand(ungroup(direction * weight))
            corrected = data.anchor.double() + update
            # Per-block amplitude can change the window mean. Reproject the actual action
            # to evaluate how much of that optimum survives the exact dynamic constraint.
            if rule == "signed":
                dynamic_update = centered(update)
                torch.testing.assert_close(dynamic_update.mean(2), torch.zeros_like(update[:, :, 0]),
                                           atol=1e-13, rtol=0)
                dynamic = data.anchor.double() + dynamic_update
                records(raw, panel, fold, f"{name}_demeaned", 1, 42, dynamic.float().cpu())
            records(raw, panel, fold, f"{name}_{rule}", 1, 42, corrected.float().cpu())
        flat = coefficient[..., 0].flatten(1).cpu().numpy()
        columns = pd.DataFrame(flat, columns=[f"coefficient_{i}" for i in range(flat.shape[1])])
        diagnostics.append(pd.concat((meta[KEYS].reset_index(drop=True).assign(arm=name, scope=panel.scope), columns),
                                     axis=1))


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    meta, _, shape = geometry()
    for path, key in ((MEASURED, "original_records"), (NUMERIC_REGISTRATION, "cases")):
        reg = json.loads(path.read_text())[key]
        assert min(min(r["coordinate_audit"][name] for name in ("raw_dx", "raw_dy")) for r in reg) > 0
    coverage, basis, experts, aux = [verify(p) for p in (COVERAGE, BASIS, EXPERTS, AUX)]
    frozen, ids = reference_receipts()
    bank, archive = MatchedWindows(), HiddenArchive()
    combination = weights()
    earlier = DRIVEN / "42_240"
    archived = checked(earlier, "physical_leads.csv.gz")
    write(OUT / "definition.json", dict(code=sha_file(__file__), protocol=sha_file(ROOT/"DIRECTION_PROTOCOL.md"),
                                        reference=sha_file(earlier/"receipt.json"), geometry=shape, models=ids,
                                        source=bank.provenance, independent_confirmation=0))
    rows, coefficients = [], []
    for fold in range(len(FOLDS)):
        state = Fold(fold, bank.fold(fold))
        _, _, _, panels = batches(state, archive, fold, coverage, basis, experts)
        anchor = FrozenReference(fold, frozen)
        short = auxiliary(fold, aux)["forward"]
        for panel, item, point in panels:
            scope = panel.scope
            if scope not in SCOPES:
                continue
            expert = point if scope == SCOPES[0] else anchor.replay(item)[1]
            data, _, roster = evaluation_inputs(panel, item, fold, expert, combination, archive, short)
            rows_meta = roster[KEYS].merge(meta[scope], on=KEYS, validate="one_to_one")
            assert len(rows_meta) == len(roster) and rows_meta[KEYS].equals(roster[KEYS])
            direction = projections(data, panel.data["refs"], rows_meta)
            score(panel, rows_meta, data, direction, fold, rows, coefficients)
    points = with_columns(pd.DataFrame(rows))
    anchor_parity(points, archived, BASE, BASE)
    pairs = [(f"{arm}_{kind}", BASE) for arm in ARMS for kind in ("signed", "positive", "demeaned")]
    pairs.extend((f"{FOCAL}_{kind}", f"{arm}_{kind}") for arm in ARMS if arm != FOCAL
                 for kind in ("signed", "positive", "demeaned"))
    values = fit_scores(points, pairs, (1,))
    values.to_csv(OUT / "paired.csv", index=False)
    pd.concat(coefficients, ignore_index=True).to_csv(OUT / "coefficients.csv.gz", index=False, compression=GZIP)
    points.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(OUT, "receipt.json", definition=sha_file(OUT/"definition.json"),
                 offline_true_coefficients=True, new_native_denoises=0, new_confirmation_opened=0)
    print(values.query('view=="full" and rate==0 and metric=="mse" and reference==@BASE')[
        ["scope", "arm", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False))


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
