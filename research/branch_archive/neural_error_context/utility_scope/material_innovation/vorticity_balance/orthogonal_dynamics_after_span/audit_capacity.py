"""Diagnose what the constrained velocity space can represent, using held labels offline."""

from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_diagonal_correction import AUX, aux
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_dynamics import ROOT, SPAN, prepare_input, span_head
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_subspaces import load as load_span, predict as predict_span
from hidden_cache import HiddenArchive, RECORD
from intersection import defect
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_external import GZIP
from score_supervised import later_only
from train_prefix import configure

OUT = ROOT / "capacity"
ARMS = ("future_orthogonal", "future_exact_full", "future_exact_lift", "fixed_exact_previous")
ITERATIONS = 128


def lift(x, shape):
    return F.interpolate(x, size=shape, mode="trilinear", align_corners=False)


def lift_adjoint(field):
    n, c, t, h, w = field.shape
    with torch.enable_grad():
        low = field.new_zeros((n, c, t, h//2, w//2), requires_grad=True)
        return torch.autograd.grad(lift(low, (t, h, w)), low, field)[0]


def dot(a, b):
    return (a*b).sum((1, 2, 3, 4), keepdim=True)


@torch.no_grad()
def solve_lift(projector, ids, target):
    """Least squares of unconstrained coefficients before lift and exact projection."""
    shape = target.shape[2:]

    def apply(value):
        return projector.project(lift(value, shape), ids)

    rhs = lift_adjoint(target)
    solution = torch.zeros_like(rhs)
    remainder, direction = rhs, rhs
    bb = dot(rhs, rhs)
    magnitude = bb
    for _ in range(ITERATIONS):
        normal = lift_adjoint(apply(direction))
        factor = magnitude/dot(direction, normal).clamp_min(1e-35)
        solution = solution+factor*direction
        remainder = remainder-factor*normal
        squared = dot(remainder, remainder)
        direction = remainder+squared/magnitude.clamp_min(1e-35)*direction
        magnitude = squared
    recovered = apply(solution)
    true_normal_residual = lift_adjoint(target-recovered)
    relative = (dot(true_normal_residual, true_normal_residual)/bb.clamp_min(1e-35)).sqrt().flatten()
    assert relative.amax() < 2e-5, relative.amax().item()
    return recovered, relative


@torch.no_grad()
def evaluate(panel, item, previous):
    e = panel.data["y"]-item.base
    one, two, three, fixed, checks = [], [], [], [], []
    for ids in torch.arange(len(e), device=e.device).split(8):
        chart = item.projector
        r = e[ids].double()
        span_free = chart.project(r, ids, mean_free=False)
        joint = chart.project(r, ids)
        same_lift, convergence = solve_lift(chart, ids, joint)
        fixed_part = chart.project(previous[ids].double(), ids)
        err = lambda action: (r-action).square().mean((1, 2, 3, 4))
        mine, exact, coarse, all_free = (err(a) for a in (fixed_part, joint, same_lift, span_free))
        assert ((all_free <= exact+1e-10) & (exact <= coarse+1e-10)).all()
        assert ((coarse <= err(0)+1e-10) & (exact <= mine+1e-10)).all()
        for a in (joint, same_lift, fixed_part):
            m, orth = defect(a, chart.bases[ids])
            assert max(m, orth) < 2e-9
        torch.testing.assert_close((r-joint).square().sum()+joint.square().sum(),
                                   r.square().sum(), rtol=2e-9, atol=1e-10)
        one.append(span_free.float())
        two.append(joint.float())
        three.append(same_lift.float())
        fixed.append(fixed_part.float())
        checks.extend(convergence.cpu().tolist())
    return (torch.cat(one), torch.cat(two), torch.cat(three), torch.cat(fixed)), checks


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts, auxiliary, span = map(verify, (COVERAGE, BASIS, EXPERTS, AUX, SPAN))
    OUT.mkdir(exist_ok=True)
    raw, convergence = [], []
    for fold in range(len(FOLDS)):
        _, _, _, held = batches(bank, archive, fold, coverage, basis, experts)
        prefix, anchor = aux(fold, auxiliary), span_head(fold, span)
        path = SPAN / str(fold) / "orthogonal_trained"
        assert sha_file(path / "receipt.json") == span["fits"][f"{fold}/orthogonal_trained"]
        earlier = load_span(path, 480)
        for panel, legal, _ in held:
            item = prepare_input(legal, prefix, anchor)
            previous = predict_span(earlier, item.diagonal, "orthogonal_trained")[1]
            updates, normal_error = evaluate(panel, item, previous)
            records(raw, panel, fold, "span_anchor", 0, 42, item.base.cpu())
            for arm, delta in zip(ARMS, updates):
                records(raw, panel, fold, arm, 0, 42, (item.base+delta).cpu())
            convergence.append(panel.data["rows"][["file", "group", "rate", "boundary"]].assign(
                scope=panel.scope, fold=fold, relative_normal_residual=normal_error))
            print(f"fold {fold} {panel.scope} solver max residual {max(normal_error):.2e}", flush=True)
    values = with_columns(pd.DataFrame(raw))
    values.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(convergence, ignore_index=True).to_csv(OUT / "convergence.csv", index=False)
    pairs = [(arm, "span_anchor") for arm in ARMS]
    repeat = later_only(values, pairs).query("checkpoint==480").assign(checkpoint=0)
    table = pd.concat([fit_scores(values, pairs, [0]), repeat], ignore_index=True)
    table.to_csv(OUT / "paired.csv", index=False)
    save_receipt(OUT, "receipt.json", code=sha_file(Path(__file__)), truth_assisted=list(ARMS[:3]),
                 source=bank.provenance, cache=sha_file(RECORD / "receipt.json"),
                 frozen=sha_file(SPAN / "receipt.json"), iterations=ITERATIONS,
                 new_native_denoises=0, new_confirmation_opened=0)
    detail = table.query("view=='full' and rate==0 and metric in ['mse', 'dynamic', 'lag1', 'lag4']")
    print(detail[["scope", "arm", "metric", "effect_pct"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
