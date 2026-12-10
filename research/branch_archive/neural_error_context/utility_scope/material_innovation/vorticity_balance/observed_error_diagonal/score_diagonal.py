"""Pair full chronological forecasts and retain the signed increment utility."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from diagonal_model import ARMS
from fit_diagonal_correction import ROOT, SHELF
from fit_dictionary import OUTPUT, STEPS
from fit_horizon_state import save_receipt
from fit_supervised import ROOT as SUPERVISED, SHELF as SUP_FITS
from physical_scores import fit_scores
from score_components import checked
from score_decoder import fit_table
from score_dictionary import BASELINES, NAMES, curves
from score_medium import METRICS, phases
from score_supervised import later_only
from score_window import assert_common

NAMES.update(diagonal_signed="Shared signed residual", diagonal_unsigned="Shared unsigned residual",
             diagonal_mispaired="Matched mispaired residual", diagonal_disagreement="Forecast disagreement",
             free_terminal_aligned_current="Terminal increment")


def run(seeds):
    folders = [SHELF / str(seed) for seed in seeds]
    frames = [checked(path, "physical_leads.csv.gz") for path in folders]
    frozen = OUTPUT / "42"
    terminal = SUPERVISED / "free_increments"
    supervised = SUP_FITS / "42"
    original = ("issued", "frozen", "free_tangent", "amplitude_only")
    field = "free_terminal_aligned_current"
    legacy, _, _, refs = fit_table()
    baselines = pd.concat((
        checked(frozen, "physical_leads.csv.gz").query("arm in @original"),
        checked(terminal, "physical_leads.csv.gz").query("arm==@field"),
        checked(supervised, "physical_leads.csv.gz").query("arm=='lag_supervised'"),
        legacy[legacy.arm.isin(BASELINES)],
    ), ignore_index=True)
    values = pd.concat((*frames, baselines), ignore_index=True)
    assert_common(values)
    pairs = [(name, ref) for name in ARMS for ref in (*original, field, "lag_supervised", *BASELINES)]
    pairs += [(ARMS[0], name) for name in ARMS[1:]]
    score = pd.concat((fit_scores(values, pairs, STEPS), later_only(values, pairs)), ignore_index=True)
    folder = ROOT / ("score_"+"_".join(map(str, seeds)))
    folder.mkdir(exist_ok=True)
    score.to_csv(folder / "paired.csv", index=False)
    physical = phases(values)
    physical.to_csv(folder / "file_scores.csv", index=False)
    physical.groupby(["scope", "rate", "arm", "checkpoint"])[list(METRICS)].mean().to_csv(
        folder / "absolute_scores.csv")
    effects = pd.concat([checked(path, "signed_leads.csv.gz") for path in folders], ignore_index=True)
    np.testing.assert_allclose(effects.reference_mse-effects.twice_alignment+effects.action_energy,
                               effects.corrected_mse, rtol=3e-6, atol=2e-9)
    regions = {"full": effects, "late5": effects[effects.lead.ge(16)], "early5": effects[effects.lead.le(5)]}
    measures = ["reference_mse", "twice_alignment", "action_energy", "corrected_mse"]
    by_region = [sub.groupby(["scope", "rate", "arm", "file"])[measures].mean().groupby(
        level=[0, 1, 2]).mean().assign(region=name) for name, sub in regions.items()]
    pd.concat(by_region).to_csv(folder / "signed_utility.csv")
    curves(values, folder, 480, {"native", "issued", field, *ARMS})
    if len(seeds) > 1:
        for seed, frame in zip(seeds, frames):
            fit_scores(pd.concat((frame, baselines), ignore_index=True), pairs, [480]).to_csv(
                folder / f"seed_{seed}.csv", index=False)
    save_receipt(folder, "receipt.json", code=sha_file(Path(__file__)),
                 sources={str(p.relative_to(ROOT.parent)): sha_file(p / "receipt.json")
                          for p in (*folders, frozen, terminal, supervised, *refs)},
                 new_native_denoises=0, new_confirmation_opened=0)
    show = score.query("view=='full' and rate==0 and metric=='mse' and checkpoint==480")
    print(show[show.reference.isin(("issued", *ARMS[1:]))][
        ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", choices=(42, 7, 109), type=int, default=[42], nargs="+")
    run(cli.parse_args().seeds)
