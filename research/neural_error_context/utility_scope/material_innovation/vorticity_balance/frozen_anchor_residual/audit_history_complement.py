"""Audit whether a real DiPred-conditioned reference still complements a strict-history forecast."""

import numpy as np
import pandas as pd
import torch
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from band_geometry import coefficients
from data_band import MatchedWindows
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from frozen_reference import ROOT, FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from medium_matching import matched_ids
from physical_fields import BANDS, KEYS, SCOPES, geometry, masks
from physical_scores import fit_scores
from regime_data import HISTORY
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "history_complement"
MAIN = ("midpoint", "source_shared", "source_medium")
LABEL = {"native": "Native DiPred", "pure_history": "Strict history ensemble",
         "strong_frozen": "Fixed DiPred-conditioned forecast", "source_medium": "Source-fitted blend"}


def cross_terms(history, strong, target):
    residual, action = (target - history).double(), (strong - history).double()
    axes = (1, 2, 3, 4)
    return pd.DataFrame(dict(
        history_mse=residual.square().mean(axes).cpu().numpy(),
        strong_mse=(target.double() - strong.double()).square().mean(axes).cpu().numpy(),
        twice_alignment=(2 * (residual * action).mean(axes)).cpu().numpy(),
        energy=action.square().mean(axes).cpu().numpy(),
    ))


def coefficients_for(table, fold):
    by_file = table.groupby(["medium", "rate", "file"])[["twice_alignment", "energy"]].mean()
    rows = []
    for tag in ("both", "piv", "cfd"):
        use = by_file if tag == "both" else by_file.loc[tag]
        for rate in (1, 2):
            moments = use.xs(rate, level="rate").mean()
            rows.append(dict(medium=tag, rate=rate, fold=fold,
                             weight=float(np.clip(moments.twice_alignment / (2 * moments.energy), 0, 1)),
                             source_alignment=moments.twice_alignment, source_energy=moments.energy))
    return pd.DataFrame(rows)


def auditable_source(bank, fold, training, target, orthogonal):
    a, b, _, matches, *_ = bank.fold(fold)
    n = len(a.data["rows"])
    ids = matched_ids(matches, n)
    lookup = ((a, ids["measured"], "piv"), (b, [j - n for j in ids["numerical"]], "cfd"))
    p = training.base.fine.data.centers[:, 0] + training.action
    rows, cursor = [], 0
    for panel, take, medium in lookup:
        pick = slice(cursor, cursor + len(take))
        np.testing.assert_allclose(training.base.fine.data.rates[pick].cpu(),
                                   panel.data["rows"].iloc[take].rate.to_numpy())
        torch.testing.assert_close(target[pick], panel.data["y"][take], rtol=0, atol=0)
        torch.testing.assert_close(training.base.fine.data.native[pick], panel.data["refs"]["native"][take],
                                   rtol=0, atol=0)
        point = p[pick] if medium == "piv" else orthogonal[pick]
        history = panel.data["refs"][HISTORY][take]
        fields = cross_terms(history, point, target[pick])
        keys = panel.data["rows"].iloc[take][KEYS[:-1]].reset_index(drop=True)
        rows.append(pd.concat((keys.assign(medium=medium, fold=fold), fields), axis=1))
        cursor += len(take)
    assert cursor == len(target)
    return pd.concat(rows, ignore_index=True)


def evaluate(panel, strong, table, meta, fold, scores, raw_utility, band_stats):
    history, native = (panel.data["refs"][k] for k in (HISTORY, "native"))
    truth = panel.data["y"]
    action = strong - history
    terms = cross_terms(history, strong, truth)
    np.testing.assert_allclose(terms.history_mse - terms.twice_alignment + terms.energy,
                               terms.strong_mse, rtol=1e-6, atol=1e-9)
    joined = pd.concat((meta[["scope", *KEYS]], terms), axis=1)
    w = {}
    tag = "piv" if panel.scope == SCOPES[0] else "cfd"
    for name, medium in (("source_shared", "both"), ("source_medium", tag)):
        effective = table[table.medium.eq(medium)].set_index("rate").weight
        w[name] = meta.rate.map(effective).to_numpy()
    w["midpoint"] = np.full(len(meta), .5)
    w["oracle_per_window"] = np.clip(terms.twice_alignment / (2 * terms.energy.clip(lower=1e-16)), 0, 1).to_numpy()
    raw_utility.append(joined.assign(**{f"{a}_weight": value for a, value in w.items()}))
    fixed = dict(native=native, strong_frozen=strong, pure_history=history)
    for mode, p in fixed.items():
        records(scores, panel, fold, mode, 0, 42, p.cpu())
    for mode, weight in w.items():
        a = strong.new_tensor(weight)[:, None, None, None, None]
        records(scores, panel, fold, mode, 1, 42, (history + a * action).cpu())

    e, d = (coefficients(v.double()) for v in (truth - history, action))
    for name, mask in masks(meta, e).items():
        masked = mask[:, None, None]
        axes = (1, 2, 3, 4)
        energy = (d * masked).square().mean(axes)
        alignment = (2 * e * d * masked).mean(axes)
        risk = (e * masked).square().mean(axes)
        grid = meta[["scope", *KEYS]].assign(
            band=name, band_history=risk.cpu().numpy(), band_twice_alignment=alignment.cpu().numpy(),
            band_energy=energy.cpu().numpy())
        for arm in (*MAIN, "oracle_per_window"):
            a = energy.new_tensor(w[arm])
            grid[arm] = (risk - a * alignment + a.square() * energy).cpu().numpy()
        band_stats.append(grid)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    grids, _, coordinates = geometry()
    coverage, basis, expert = map(verify, (COVERAGE, BASIS, EXPERTS))
    receipts, hashes = reference_receipts()
    bank, archive = MatchedWindows(), HiddenArchive()
    design = dict(data=bank.provenance, anchors=hashes, coordinates=coordinates,
                  signed_audit=sha_file(ROOT / "direction_audit" / "receipt.json"),
                  stages=sha_file(RECORD / "receipt.json"), code=sha_file(__file__),
                  protocol=sha_file(ROOT / "COMPLEMENT_PROTOCOL.md"))
    write(OUT / "design.json", design)
    sources, weights, forecasts, utility, bands = [], [], [], [], []
    for fold in range(len(FOLDS)):
        training, target, _, held = batches(bank, archive, fold, coverage, basis, expert)
        frozen = FrozenReference(fold, receipts)
        _, ortho = frozen.replay(training)
        source = auditable_source(bank, fold, training, target, ortho)
        weight = coefficients_for(source, fold)
        sources.append(source)
        weights.append(weight)
        for panel, item, p in held:
            if panel.scope not in SCOPES:
                continue
            keys = panel.data["rows"].assign(fold=fold)[KEYS].reset_index(drop=True)
            meta = keys.merge(grids[panel.scope], on=KEYS, validate="one_to_one").assign(scope=panel.scope)
            assert meta[KEYS].equals(keys) and set(meta.file).isdisjoint(source.file)
            strong = p if panel.scope == SCOPES[0] else frozen.replay(item)[1]
            evaluate(panel, strong, weight, meta, fold, forecasts, utility, bands)
        print(f"Fold {fold}: {len(source)} authorized source windows. Held data only scored.", flush=True)
    raw = with_columns(pd.DataFrame(forecasts))
    archived = checked(ROOT / "state_fits" / "42", "physical_leads.csv.gz")
    for arm in ("pure_history", "strong_frozen", "native"):
        anchor_parity(raw, archived, arm, arm)
    keys = ["scope", *KEYS]
    band = pd.concat(bands, ignore_index=True)
    observed = pd.concat(utility, ignore_index=True).set_index(keys)
    band_sum = band.groupby(keys)[["band_history", "band_twice_alignment", "band_energy"]].sum()
    np.testing.assert_allclose(band_sum, observed.loc[band_sum.index, ["history_mse", "twice_alignment", "energy"]],
                               rtol=5e-7, atol=3e-10)
    pd.concat(sources, ignore_index=True).to_csv(OUT / "source_cross_terms.csv.gz", index=False, compression=GZIP)
    pd.concat(weights, ignore_index=True).to_csv(OUT / "source_weights.csv", index=False)
    band.to_csv(OUT / "held_band_terms.csv.gz", index=False, compression=GZIP)
    observed.reset_index().to_csv(OUT / "held_cross_terms.csv", index=False)
    raw.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    comparisons = [(a, b) for a in (*MAIN, "oracle_per_window") for b in ("pure_history", "strong_frozen")]
    fit_scores(raw, comparisons, (1,)).to_csv(OUT / "paired.csv", index=False)
    curves, plot_ids = [], []
    for (scope, rate), trace in raw[raw.arm.isin(LABEL)].groupby(["scope", "rate"]):
        t = trace.groupby(["arm", "file", "lead"]).mse.mean().groupby(level=["arm", "lead"]).mean().unstack("arm")
        plot_ids.append(OUT / f"{scope}_{rate}")
        render(t, LABEL, plot_ids[-1])
        curves.append(t.reset_index().assign(scope=scope, rate=rate))
    pd.concat(curves, ignore_index=True).to_csv(OUT / "curves.csv", index=False)
    figures = list(OUT.glob("*.png"))
    assert len(figures) == 8 and all(Image.open(f).size == (1500, 600) for f in figures)
    save_receipt(OUT, "receipt.json", design=sha_file(OUT / "design.json"), windows_each=64,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
