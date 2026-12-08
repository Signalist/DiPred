"""Score held original trajectories and render complete lead-wise curves."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_predictor_span import ROOT as SPAN
from fit_projected_support import ARTIFACTS, ROOT
from fit_residual_coordinates import DEPENDENCY
from physical_scores import fit_scores
from projected_context import ARMS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_direction_readout import NAMES, curves
from score_forecast_stress import previous
from score_medium import METRICS, phases
from score_window import assert_common


def comparisons(data):
    pairs = [(arm, "frozen") for arm in ARMS]
    pairs += [("projected", arm) for arm in ARMS if arm != "projected"]
    pairs += [("projected", arm) for arm in ("native", "simple_refit", "native_neural", "history_neural",
                                             "source_lead_blend", "inverse_span", "calibrated_observed",
                                             "calibrated_shifted", "published_fforma6") if arm in set(data.arm)]
    return pairs


def run():
    span = SPAN / "42_480"
    old, sources = previous("measured", 42)
    raw = checked(ARTIFACTS, "physical_leads.csv.gz")
    prior = checked(span, "source_inverse_leads.csv.gz")
    anchor_parity(raw, prior, "frozen", "frozen")
    old = old[old.arm.isin(("simple_refit", "empirical_replayed", "published_fforma6"))]
    calibration = ROOT.parent / "observed_residual_coordinates" / "calibration_controls" / "fit"
    existing = checked(calibration, "physical_leads.csv.gz")
    existing = existing[existing.arm.isin(("calibrated_observed", "calibrated_shifted"))]
    inherited = checked(DEPENDENCY, "physical_leads.csv.gz")
    inherited = inherited[inherited.arm.isin(("native", "native_neural", "history_neural", "source_lead_blend"))]
    fixed = inherited[inherited.checkpoint.isin((0, 960))].assign(checkpoint=0)
    data = pd.concat((raw, old, existing, fixed, prior[prior.arm.eq("inverse_span")]), ignore_index=True)
    assert_common(data)
    out = ROOT / "score"
    out.mkdir(exist_ok=True)
    summary = fit_scores(data, comparisons(data), [240, 480])
    summary.to_csv(out/"paired.csv", index=False)
    details = phases(data)
    details.to_csv(out/"file_scores.csv", index=False)
    details.groupby(["scope", "arm", "rate", "checkpoint"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    utility = checked(ARTIFACTS, "signed_utility.csv.gz")
    keys = ["scope", "rate", "arm", "region"]
    scores = ["reference_mse", "twice_alignment", "energy", "updated_mse"]
    utility.groupby(keys+["file"])[scores].mean().groupby(level=[0,1,2,3]).mean().to_csv(out/"signed_utility.csv")
    NAMES.update(projected="Projected past error", raw_matched="Equal-energy raw error",
                 motion_matched="Equal-energy motion", location_mismatch="Misplaced projected error",
                 absolute_matched="Unsigned projected error", frozen="Frozen inverse MSE")
    curves(data, out, 480, {"native", "inverse_span", "frozen", *ARMS})
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)),
                 sources={str(x.relative_to(ROOT.parent)):sha_file(x/"receipt.json")
                          for x in (ARTIFACTS, span, calibration, DEPENDENCY, *sources)},
                 new_native_denoises=0, new_confirmation_opened=0)
    fields = ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]
    final = summary.query("checkpoint==480 and view=='full' and metric=='mse' and rate==0 and arm=='projected'")
    print(final[fields].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
