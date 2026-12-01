"""Decompose MSE changes with equal weight for each physical Reynolds group."""
import json

import pandas as pd

from .data import ROOT
from .paired_results import SPANS


def compare(cohort, primary, baselines, horizon):
    folder = ROOT / "results/summary"
    conditions = pd.read_csv(folder / f"{cohort}_conditions.csv.gz")
    files = pd.read_csv(folder / f"{cohort}_files.csv.gz")
    records = []
    for lo, hi in SPANS:
        if hi > horizon:
            continue
        cond_span = conditions[(conditions.lo == lo) & (conditions.hi == hi)]
        if cond_span.empty:
            continue
        file_span = files[(files.lo == lo) & (files.hi == hi)]
        scores = file_span.pivot(index=["condition", "file"], columns="arm", values="mse")
        if scores.isna().any().any():
            raise ValueError(f"Unpaired files in {cohort} at {lo}–{hi}")
        target = cond_span[cond_span.arm == primary].set_index("condition").sort_index()
        if target.empty:
            raise ValueError(f"Missing {primary} in {cohort}")
        for arm in baselines:
            if arm not in scores:
                continue
            comp = cond_span[cond_span.arm == arm].set_index("condition").sort_index()
            if not comp.index.equals(target.index):
                raise ValueError(f"Unpaired conditions for {arm} in {cohort}")
            delta = (comp.select_dtypes("number") - target.select_dtypes("number")).mean()
            mse, baseline = target.mse.mean(), comp.mse.mean()
            records.append(dict(
                cohort=cohort, primary=primary, comparator=arm, lo=lo, hi=hi,
                mse=mse, baseline=baseline, relative_reduction=1 - mse / baseline,
                condition_wins=int((target.mse < comp.mse).sum()), conditions=len(target),
                file_wins=int((scores[primary] < scores[arm]).sum()), files=len(scores),
                reduction_mse=delta.mse, window_mean=delta.dc,
                within_window_fluctuation=delta.mse - delta.dc,
                predicted_fluctuation_energy=delta.pred_ac, truth_prediction_cross_term=-2 * delta.cross_ac,
                pod_radius=delta.plane_radius, pod_angle=delta.plane_angle, pod_complement=delta.outside_plane,
                high_wavenumber=delta.high_k_mse, window_boundary=delta.jump_mse,
            ))
    return pd.DataFrame(records)


def run():
    receipt = json.loads((ROOT / "results/freeze_airfoil_posterior.json").read_text())
    name = receipt["primary"]
    primary = "posterior_" + name
    controls = [primary + "_exchangeable", "native", "flat", "background", "gain_separate",
                "naca_direction", "previous_plus", "posterior_region_simple" if "region_" in name else "posterior_simple"]
    controls.extend(f"posterior_{action}__{name}" for action in
                    ["minus", "energy", "drop", "static", "open", "prior", "prior_after_first"])
    wake = "forced_test_1200_grid_b42_c42_s42"
    results = [
        compare(wake, "modal_ordered_oof", ["native", "strong", "open", "modal_unordered_oof",
                "modal_prior_oof", "modal_open_oof", "modal_no_pulse_oof"], 1200),
        compare(wake, "modal_equal_plus_oof", ["modal_equal_minus_oof", "modal_energy_oof"], 1200),
    ]
    for operator in ["dipred", "foil_fno"]:
        for horizon, layout in [(400, "original"), (840, "grid")]:
            cohort = f"{operator}_test_{horizon}_{layout}_b42_c42_s42"
            results.append(compare(cohort, primary, controls, horizon))
        cohort = f"foil_archive_{operator}_transfer_960_matched_dt_b42_c42_s42"
        results.append(compare(cohort, primary, controls, 960))
    table = pd.concat(results, ignore_index=True)
    table.to_csv(ROOT / "results/confirmation_effects.csv", index=False)


if __name__ == "__main__":
    run()
