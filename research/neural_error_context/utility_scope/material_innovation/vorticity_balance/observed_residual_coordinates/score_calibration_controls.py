"""Compare fixed calibration across the three readout seeds and matched frames."""

import pandas as pd

from acquire_poitiers import sha_file
from fit_calibration_controls import ROOT
from fit_horizon_state import save_receipt
from fit_residual_coordinates import DEPENDENCY
from physical_scores import fit_scores
from score_components import checked
from score_coordinates import prior_parity
from score_direction_readout import NAMES, curves
from score_medium import METRICS

NAMES.update(calibrated_observed="Source-held scalar, observed frame",
             calibrated_shifted="Source-held scalar, shifted frame",
             uncalibrated_observed_coords="Unscaled observed frame",
             uncalibrated_shifted_coords="Unscaled shifted frame")


def run():
    folder, output = ROOT / "fit", ROOT / "score"
    output.mkdir(exist_ok=True, parents=True)
    new = checked(folder, "physical_leads.csv.gz")
    previous = checked(DEPENDENCY, "physical_leads.csv.gz")
    prior_parity(new, previous, {"source_inverse"})
    refs = {"native", "source_lead_blend", "native_neural", "history_neural", "average"}
    data = pd.concat((new, previous[previous.arm.isin(refs)]), ignore_index=True)
    pairs = [(k, "source_inverse") for k in ("calibrated_observed", "calibrated_shifted",
                                           "uncalibrated_observed_coords", "uncalibrated_shifted_coords")]
    pairs.extend((k, r) for k in ("calibrated_observed", "calibrated_shifted") for r in sorted(refs))
    pairs.extend((("calibrated_observed", "calibrated_shifted"),
                  ("calibrated_observed", "uncalibrated_observed_coords"),
                  ("calibrated_shifted", "uncalibrated_shifted_coords")))
    table = fit_scores(data, pairs, [0])
    table.to_csv(output/"paired.csv", index=False)
    for seed in (42, 7, 109):
        same = pd.concat((new[new.seed.eq(seed)], previous[previous.arm.isin(refs)]), ignore_index=True)
        fit_scores(same, pairs, [0]).to_csv(output/f"seed_{seed}.csv", index=False)
    k = ["scope", "rate", "arm"]
    data.groupby(k+["file", "seed"])[list(METRICS)].mean().groupby(level=[0, 1, 2, 3]).mean().groupby(
        level=[0, 1, 2]).mean().to_csv(output/"absolute_scores.csv")
    curves(data, output, 0, {"native", "source_inverse", "source_lead_blend", "uncalibrated_observed_coords",
                             "calibrated_observed", "calibrated_shifted"})
    save_receipt(output, "receipt.json", code=sha_file(__file__), fit=sha_file(folder/"receipt.json"),
                 baseline=sha_file(DEPENDENCY/"receipt.json"), new_native_denoises=0, new_confirmation_opened=0)
    v = table.query("scope=='measured_original' and rate==0 and view=='full' and metric=='mse'")
    print(v[["arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
