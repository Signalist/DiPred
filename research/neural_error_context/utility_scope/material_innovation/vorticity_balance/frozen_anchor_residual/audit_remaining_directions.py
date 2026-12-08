"""Measure the independent signed opportunity after replaying the stronger frozen point."""

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_directions import centered, slope, support
from band_geometry import coefficients
from data_band import MatchedWindows
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_reference import ARCHIVE, ORTHOGONAL, ROOT, FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive, tensor_keys
from physical_fields import BANDS, KEYS, SCOPES, geometry, masks
from regime_data import HISTORY
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "direction_audit"
EPS = 1e-16
LABELS = ("expert", "strong")
BLOCKS = {"full20": slice(None), "early5": slice(0, 5), "late5": slice(15, 20)}


def same_file_controls(rows):
    twin = np.empty(len(rows), dtype=np.int64)
    for ids in rows.groupby(["file", "rate"]).indices.values():
        assert len(ids) == 2 and rows.iloc[ids].boundary.nunique() == 2
        twin[ids] = ids[::-1]
    assert np.array_equal(twin[twin], np.arange(len(rows)))
    return twin


def design_fields(panel, item, expert, span, orthogonal, aux, rows):
    x = panel.data["x"]
    rate = x.new_tensor(rows.rate.to_numpy())
    error, motion = support(x, rate, aux)
    time = torch.arange(1, 21, device=x.device, dtype=x.dtype)[None, None, :, None, None]

    def lift(value):
        return (slope(value) * time).repeat_interleave(4, -2).repeat_interleave(4, -1)

    data = item.base.fine.data
    native = panel.data["refs"]["native"]
    history = panel.data["refs"][HISTORY]
    previous_directions = (
        data.centers[:, 0] - expert, history - expert, data.direction,
        native - data.centers[:, 1], span - expert, orthogonal - span,
    )
    signed = lift(error)
    raw = dict(
        support_error=signed, support_mispaired=signed[same_file_controls(rows)],
        support_motion=lift(motion), observed_trend=(x[:, :, -1:] - x[:, :, -5:-4]) * time / 4,
        native_gap=native - expert,
    )
    return (
        {name: coefficients(centered(value.double())) for name, value in raw.items()},
        tuple(coefficients(value.double()) for value in previous_directions),
    )


def basis_for(fields):
    unit = []
    for value in fields:
        remaining = remove(value, unit)
        norm = remaining.norm(dim=1, keepdim=True)
        keep = norm > (1e-8 * value.norm(dim=1, keepdim=True)).clamp_min(EPS)
        unit.append(torch.where(keep, remaining / norm.clamp_min(EPS), 0))
    return unit


def remove(vector, unit):
    residual = vector
    for _ in range(2):
        for u in unit:
            residual = residual - (residual * u).sum(1, keepdim=True) * u
    return residual


def activity(strong, band):
    return (.1 * (strong.diff(dim=2) * band).square().mean((1, 2, 3, 4)).sqrt())


def examine(rows, targets, anchor, choices, previous, mask, block, view, band):
    n = len(rows)
    scale = activity(anchor["strong"], mask)
    anchor_error = {name: targets - value for name, value in anchor.items()}
    stable_delta = ((anchor["strong"] - anchor["expert"]) * mask).flatten(1)

    def flatten(x):
        return (x * mask).reshape(n, -1)

    axes = tuple(flatten(x) for x in previous)
    unit = basis_for(axes)
    span_defect = max(float((u * v).sum(1).abs().max()) for i, u in enumerate(unit) for v in unit[:i])
    assert span_defect < 1e-10, span_defect
    rank = sum(u.square().sum(1) > .5 for u in unit)
    label = rows.assign(view=view, lead_block=block, lead_count=targets.shape[2], band=band,
                        forecast_span_rank=rank.cpu().numpy())
    results, coverage = [], []
    vectors = {name: flatten(x) for name, x in choices.items()}
    outside = {name: remove(x, unit) for name, x in vectors.items()}
    for name, raw in outside.items():
        defect = max(float((raw * u).sum(1).abs().max()) for u in unit)
        assert defect < 1e-10, (name, defect)
    for ref, native_error in anchor_error.items():
        e = flatten(native_error)
        total = native_error.square().mean((1, 2, 3, 4))
        energy = e.square().mean(1)
        outside_energy = remove(e, unit).square().mean(1)
        coverage.append(label.assign(anchor=ref, reference_mse=total.cpu().numpy(),
                                     band_mse=energy.cpu().numpy(),
                                     band_outside_mse=outside_energy.cpu().numpy()))
    for space, fields in (("raw", vectors), ("outside_span", outside)):
        for name, f in fields.items():
            norm = f.norm(dim=1)
            original = vectors[name].norm(dim=1)
            active = norm > (1e-8 * original).clamp_min(EPS)
            direction = torch.where(active[:, None], f / norm[:, None].clamp_min(EPS), 0)
            action = direction * (scale * np.sqrt(f.shape[1]))[:, None]
            power = action.square().mean(1)
            torch.testing.assert_close(power, active * scale.square(), rtol=1e-10, atol=1e-14)
            expected = (2 * stable_delta * action).mean(1)
            by_anchor = {}
            for ref, native_error in anchor_error.items():
                e = flatten(native_error)
                total = native_error.square().mean((1, 2, 3, 4))
                dot = (e * action).mean(1)
                bounded = (dot / power.clamp_min(EPS)).clamp(0, 4)
                by_anchor[ref] = 2 * dot - power
                results.append(label.assign(
                    anchor=ref, space=space, arm=name, reference_mse=total.cpu().numpy(),
                    band_mse=e.square().mean(1).cpu().numpy(),
                    active=active.cpu().numpy(),
                    retained_energy=(norm / original.clamp_min(EPS)).square().cpu().numpy(),
                    cosine=((direction * e).sum(1) / e.norm(dim=1).clamp_min(EPS)).cpu().numpy(),
                    energy=power.cpu().numpy(), twice_alignment=(2 * dot).cpu().numpy(),
                    signed_gain=by_anchor[ref].cpu().numpy(),
                    bounded_oracle=(2 * bounded * dot - bounded.square() * power).cpu().numpy(),
                    anchor_change=expected.cpu().numpy()))
            torch.testing.assert_close(by_anchor["expert"] - by_anchor["strong"], expected,
                                       rtol=1e-9, atol=1e-12)
    return pd.concat(results, ignore_index=True), pd.concat(coverage, ignore_index=True)


def evaluate(panel, rows, expert, span, orthogonal, choices, previous):
    strong = expert if panel.scope == SCOPES[0] else orthogonal
    points = dict(expert=coefficients(expert.double()), strong=coefficients(strong.double()))
    y = coefficients(panel.data["y"].double())
    grids = masks(rows, y)
    score, coverage = [], []
    for name in BANDS:
        cases = [(block, "full", np.arange(len(rows)), leads) for block, leads in BLOCKS.items()]
        for rate, leads in ((1, list(range(1, 20, 2))), (2, list(range(10)))):
            cases.append(("common10", "common_time", np.flatnonzero(rows.rate.eq(rate)), leads))
        for block, view, take, leads in cases:
            def subset(x):
                return x[take][:, :, leads]

            raw, budget = examine(rows.iloc[take], subset(y), {k: subset(v) for k, v in points.items()},
                                  {k: subset(v) for k, v in choices.items()}, tuple(map(subset, previous)),
                                  grids[name][take, None, None], block, view, name)
            score.append(raw)
            coverage.append(budget)
    result, budget = pd.concat(score, ignore_index=True), pd.concat(coverage, ignore_index=True)
    for ref, point in (("expert", expert), ("strong", strong)):
        m = budget.query('anchor == @ref and lead_block == "full20"')
        seen = m.groupby(KEYS).band_mse.sum().reindex(pd.MultiIndex.from_frame(rows[KEYS]))
        expected = (panel.data["y"].double() - point.double()).square().mean((1, 2, 3, 4))
        np.testing.assert_allclose(seen.to_numpy(), expected.cpu().numpy(), rtol=1e-11)
    return result, budget


def summarize(trace, budget):
    keys = ["scope", "view", "lead_block", "band", "anchor", "rate"]
    raw_cols = ["reference_mse", "band_mse", "active", "retained_energy", "cosine", "energy",
                "twice_alignment", "signed_gain", "bounded_oracle", "anchor_change"]
    sum_cols = ["reference_mse", "band_mse", "band_outside_mse", "forecast_span_rank"]
    tables = []
    for data, group, cols in ((trace, keys + ["space", "arm"], raw_cols), (budget, keys, sum_cols)):
        files = data.groupby([*group, "file"])[cols].mean()
        result = files.groupby(level=group).mean().reset_index()
        for metric in set(cols) - {"reference_mse", "active", "retained_energy", "cosine", "forecast_span_rank"}:
            result[f"{metric}_pct"] = 100 * result[metric] / result.reference_mse
        tables.append(result)
    return tables


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    rows_by_scope, roster, grids = geometry()
    roster.to_csv(OUT / "matched_roster.csv", index=False)
    coverage, basis, experts, short = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    refs, registered = reference_receipts()
    bank, archive = MatchedWindows(), HiddenArchive()
    design = dict(
        code={p.name: sha_file(p) for p in (ROOT / "PROTOCOL.md", ROOT / "frozen_reference.py", ROOT / "audit_remaining_directions.py")},
        archives=registered, past_short=sha_file(AUX / "receipt.json"),
        experts=sha_file(EXPERTS / "receipt.json"), cache=sha_file(RECORD / "receipt.json"),
        geometry=grids, data=bank.provenance, new_native_denoises=0, new_confirmation_opened=0,
    )
    write(OUT / "design.json", design)
    score, remaining, identities, predictions, roster = [], [], {}, [], []
    for fold in range(len(FOLDS)):
        _, _, _, held = batches(bank, archive, fold, coverage, basis, experts)
        frozen = FrozenReference(fold, refs)
        identities[str(fold)] = frozen.weights
        short_model = auxiliary(fold, short)["forward"]
        for panel, item, expert in held:
            if panel.scope not in SCOPES:
                continue
            keys = panel.data["rows"].assign(fold=fold)[KEYS].reset_index(drop=True)
            meta = keys.merge(rows_by_scope[panel.scope], on=KEYS, validate="one_to_one")
            assert meta[KEYS].equals(keys)
            meta = meta.assign(scope=panel.scope)
            roster.append(meta[["scope", *KEYS]].assign(x_sha256=tensor_keys(panel.data["x"])))
            span, orthogonal = frozen.replay(item)
            choices, previous = design_fields(panel, item, expert, span, orthogonal, short_model, meta)
            scored, budget = evaluate(panel, meta, expert, span, orthogonal, choices, previous)
            score.append(scored)
            remaining.append(budget)
            for key, point in (("issued_experts", expert), ("span_anchor", span), (ORTHOGONAL, orthogonal),
                               ("native", panel.data["refs"]["native"]), ("pure_history", panel.data["refs"][HISTORY]),
                               ("frozen_inverse", item.base.fine.data.centers[:, 0])):
                records(predictions, panel, fold, key, 0, 42, point.cpu())
            print(f"{panel.scope} fold {fold}: replayed {len(meta)} windows and scored 20 physical leads.", flush=True)
    fields = with_columns(pd.DataFrame(predictions))
    previous = checked(ARCHIVE, "physical_leads.csv.gz").query("scope in @SCOPES")
    prior_experts = checked(EXPERTS, "physical_leads.csv.gz").query("scope in @SCOPES")
    anchor_parity(fields, previous.query("checkpoint == 0"), "span_anchor", "span_anchor")
    anchor_parity(fields, previous.query("checkpoint == 480"), ORTHOGONAL, ORTHOGONAL)
    anchor_parity(fields, prior_experts.query("checkpoint == 480"), "issued_experts", "expert_aligned")
    anchor_parity(fields, prior_experts, "frozen_inverse", "frozen")
    trace, budget = pd.concat(score, ignore_index=True), pd.concat(remaining, ignore_index=True)
    assert trace[["cosine", "energy", "signed_gain", "bounded_oracle"]].notna().all().all()
    summary, fractions = summarize(trace, budget)
    fields.to_csv(OUT / "physical_replay.csv.gz", index=False, compression=GZIP)
    pd.concat(roster, ignore_index=True).to_csv(OUT / "input_hashes.csv", index=False)
    columns = ["scope", *KEYS, "view", "lead_block", "lead_count", "band", "forecast_span_rank"]
    trace[[*columns, "anchor", "space", "arm", "reference_mse", "band_mse", "active", "retained_energy",
           "cosine", "energy", "twice_alignment", "signed_gain", "bounded_oracle", "anchor_change"]].to_csv(
        OUT / "signed_blocks.csv.gz", index=False, compression=GZIP)
    budget[[*columns, "anchor", "reference_mse", "band_mse", "band_outside_mse"]].to_csv(
        OUT / "remaining_budget.csv.gz", index=False, compression=GZIP)
    summary.to_csv(OUT / "summary.csv", index=False)
    fractions.to_csv(OUT / "budget.csv", index=False)
    save_receipt(OUT, "receipt.json", design=sha_file(OUT / "design.json"), weights=identities,
                 windows_each=64, files_each=16, replayed_mse_leads_per_arm_each=1280,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
