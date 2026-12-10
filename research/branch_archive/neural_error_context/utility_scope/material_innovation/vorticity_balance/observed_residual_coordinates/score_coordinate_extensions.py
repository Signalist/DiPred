"""Score matched coordinate averages, aligned observed support and source-held calibration."""

import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_aligned_support import ROOT as SUPPORT, ARMS as SUPPORT_ARMS
from fit_frame_average import ROOT as AVERAGE, ARMS as AVG_ARMS
from fit_horizon_state import save_receipt
from fit_readout_calibration import ROOT as CALIBRATION
from fit_residual_coordinates import ROOT, DEPENDENCY
from physical_scores import fit_scores
from score_components import checked
from score_coordinates import prior_parity, summaries
from score_direction_readout import NAMES, curves
from score_window import assert_common

NAMES.update(
    observed_orbit="Observed coordinate average", world_orbit="World-coordinate average",
    shifted_orbit="Spatially mismatched average", motion_orbit="Motion-only average",
    support_forward="Aligned observed errors", support_reverse="Reverse alignment",
    support_wrong_age="Mismatched error ages", support_motion="Aligned observed motion",
    unscaled_observed="Unscaled coordinate model", head_held_scaled="Source-held scalar",
    head_held_window_parts="Source-held separate temporal gains", head_held_rotation="Source-held rotated gains"
)


def lists(kind):
    if kind == "average":
        return AVERAGE, AVG_ARMS, "observed_orbit", (240, 480)
    if kind == "support":
        return SUPPORT, SUPPORT_ARMS, "support_forward", (240, 480)
    arms = ("head_held_scaled", "head_held_window_parts", "head_held_rotation",
            "head_in_fit_scaled", "head_in_fit_window_parts", "head_in_fit_rotation")
    return CALIBRATION, arms, "head_held_rotation", (0,)


def run(kind):
    scope, arms, focus, budgets = lists(kind)
    folder = scope / "42_480"
    raw = checked(folder, "physical_leads.csv.gz")
    older = ROOT / "fits/42_960"
    tracked = checked(older, "physical_leads.csv.gz")
    main = checked(DEPENDENCY, "physical_leads.csv.gz")
    prior_parity(raw, main, {"source_inverse"})
    fixed = ("native", "source_lead_blend", "native_neural", "history_neural")
    obs = () if kind == "calibration" else ("observed_coords", "observed_motion")
    previous = tracked[tracked.arm.isin(obs) & tracked.checkpoint.eq(480)].assign(checkpoint=0)
    data = pd.concat((raw, main[main.arm.isin(fixed)], previous), ignore_index=True)
    assert_common(data)
    ref = [*fixed, *obs]
    if kind == "calibration":
        ref.extend(("unscaled_observed", "head_held_scaled", "head_held_window_parts",
                    "head_in_fit_scaled", "head_in_fit_window_parts", "head_in_fit_rotation"))
    pairs = [(k, "source_inverse") for k in arms]
    pairs.extend((focus, r) for r in (*arms, *ref) if focus != r)
    if kind == "calibration":
        pairs.extend(("head_held_"+code, "head_in_fit_"+code) for code in ("scaled", "window_parts", "rotation"))
    pairs = list(dict.fromkeys(pairs))
    target = scope / "score"
    target.mkdir(exist_ok=True, parents=True)
    t = fit_scores(data, pairs, list(budgets))
    t.to_csv(target / "paired.csv", index=False)
    summaries([folder], data, target)
    names = {"native", "source_inverse", *arms}
    if kind == "calibration":
        names.add("unscaled_observed")
    curves(data, target, budgets[-1], names)
    save_receipt(target, "receipt.json", code=sha_file(__file__), result=sha_file(folder / "receipt.json"),
                 baseline=sha_file(DEPENDENCY / "receipt.json"), coordinates=sha_file(older / "receipt.json"),
                 new_native_denoises=0, new_confirmation_opened=0)
    last = budgets[-1]
    p = t.query("scope=='measured_original' and view=='full' and rate==0 and metric=='mse' and checkpoint==@last")
    print(p[["arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("kind", choices=("average", "support", "calibration"))
    a = c.parse_args()
    run(a.kind)
