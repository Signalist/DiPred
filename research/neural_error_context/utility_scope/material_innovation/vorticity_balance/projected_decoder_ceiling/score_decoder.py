"""Pair output-space ceilings and actual trained predictions on the original trajectories."""

import argparse
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from audit_decoder_ceiling import ARMS as ORACLE, ROOT
from fine_query import ARMS
from fit_fine_query import ARTIFACTS
from fit_horizon_state import save_receipt
from fit_predictor_span import ROOT as SPAN
from fit_residual_coordinates import DEPENDENCY
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_direction_readout import NAMES, curves
from score_forecast_stress import previous
from score_medium import METRICS, phases
from score_window import assert_common


def fit_table():
    primary = ARTIFACTS
    prior = SPAN / "42_480"
    earlier = ROOT.parent / "projected_support" / "fit"
    paired = checked(primary, "physical_leads.csv.gz")
    source = checked(prior, "source_inverse_leads.csv.gz")
    anchor_parity(paired, source, "frozen", "frozen")
    source = source[source.arm.eq("inverse_span")]
    projection = checked(earlier, "physical_leads.csv.gz")
    projection = projection[projection.arm.eq("projected")]
    controls = checked(DEPENDENCY, "physical_leads.csv.gz")
    controls = controls[controls.arm.isin(("native", "native_neural", "history_neural", "source_lead_blend"))]
    controls = controls[controls.checkpoint.isin((0, 960))].assign(checkpoint=0)
    refs, receipt = previous("measured", 42)
    refs = refs[refs.arm.isin(("simple_refit", "published_fforma6", "empirical_replayed"))]
    data = pd.concat((paired, source, projection, controls, refs), ignore_index=True)
    assert_common(data)
    observed = set(data.arm)
    baseline = ("frozen", "inverse_span", "projected", "native", "simple_refit", "native_neural",
                "history_neural", "source_lead_blend", "published_fforma6", "empirical_replayed")
    comparison = [(name, "frozen") for name in ARMS if name != "fine_actual"]
    comparison += [("fine_actual", arm) for arm in (*baseline, "fine_interpolated", "fine_coarse_native")
                   if arm in observed]
    comparison.append(("fine_interpolated", "inverse_span"))
    return data, comparison, [240, 480], (primary, prior, earlier, DEPENDENCY, *receipt)


def ceiling_table():
    primary = ROOT / "ceiling"
    data = checked(primary, "physical_leads.csv.gz")
    comparison = [(arm, "frozen") for arm in ORACLE if arm != "frozen"]
    comparison += [(arm, "projected_original_grid") for arm in ("projected_fine_grid", "projected_full_grid")]
    return data, comparison, [0], (primary,)


def run(kind):
    out = ROOT / f"score_{kind}"
    out.mkdir(exist_ok=True)
    data, pairs, steps, parents = fit_table() if kind == "fine" else ceiling_table()
    report = fit_scores(data, pairs, steps)
    report.to_csv(out/"paired.csv", index=False)
    values = phases(data)
    values.to_csv(out/"file_scores.csv", index=False)
    values.groupby(["scope", "arm", "rate", "checkpoint"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    if kind == "fine":
        alignment = checked(ARTIFACTS, "signed_utility.csv.gz")
        keys = ["scope", "rate", "arm", "region"]
        scores = ["reference_mse", "twice_alignment", "energy", "updated_mse"]
        alignment.groupby(keys+["file"])[scores].mean().groupby(level=[0,1,2,3]).mean().to_csv(
            out/"signed_utility.csv")
        NAMES.update(frozen="Frozen inverse MSE", projected="Aligned past projection",
                     fine_interpolated="Fine grid with coarse features", fine_actual="Fine grid with fine features",
                     fine_coarse_native="Fine grid with coarse Native features")
        curves(data, out, 480, {"native", "frozen", "inverse_span", *ARMS})
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)),
                 sources={str(f.relative_to(ROOT.parent)):sha_file(f/"receipt.json") for f in parents},
                 truth_assisted=(kind=="ceiling"), new_native_denoises=0, new_confirmation_opened=0)
    keys = ["scope", "arm", "reference", "metric", "effect_pct", "group_lo", "group_hi"]
    q = report.query("scope=='measured_original' and view=='full' and metric in ['mse','dynamic','lag1'] and rate==0")
    print(q[q.checkpoint.eq(steps[-1])][keys].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("fine", "ceiling"))
    run(cli.parse_args().kind)
