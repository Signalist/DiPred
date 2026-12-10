"""Score matched physical forecasts, aggregate by original, and render all 20 leads."""

import argparse
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_dictionary import ARMS, EXPERTS, OUTPUT, ROOT, STEPS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_direction_readout import NAMES, curves
from score_medium import METRICS, phases
from score_window import assert_common

BASELINES = ("native", "simple_refit", "native_neural", "history_neural", "source_lead_blend",
             "published_fforma6")
NAMES.update(signed_dictionary="Signed error rotation", motion_dictionary="Observed motion rotation",
             shifted_dictionary="Shifted error rotation", free_tangent="Free rotation",
             amplitude_only="Amplitude only", issued="Frozen issued correction",
             frozen="Frozen inverse MSE")


def score(seeds):
    current = [OUTPUT / str(seed) for seed in seeds]
    values = [checked(path, "physical_leads.csv.gz") for path in current]
    fixed = checked(EXPERTS, "physical_leads.csv.gz")
    prior, _, _, references = fit_table()
    baselines = prior[prior.arm.isin(BASELINES)]
    for frame in values:
        anchor_parity(frame, fixed, "frozen", "frozen")
        anchor_parity(frame, fixed[fixed.checkpoint.eq(480)], "issued", "expert_aligned")
    frame = pd.concat((*values, baselines), ignore_index=True)
    assert_common(frame)
    names = set(frame.arm)
    pairs = [(arm, "issued") for arm in ARMS if arm in names]
    pairs += [("signed_dictionary", arm) for arm in (*BASELINES, "frozen", *ARMS[1:]) if arm in names]
    out = ROOT / ("score_" + "_".join(map(str, seeds)))
    out.mkdir(exist_ok=True)
    paired = fit_scores(frame, pairs, STEPS)
    paired.to_csv(out / "paired.csv", index=False)
    by_file = phases(frame)
    by_file.to_csv(out / "file_scores.csv", index=False)
    by_file.groupby(["scope", "arm", "rate", "checkpoint"])[list(METRICS)].mean().to_csv(
        out / "absolute_scores.csv")
    if len(seeds) > 1:
        for seed, value in zip(seeds, values):
            fit_scores(pd.concat((value, baselines), ignore_index=True), pairs, [480]).to_csv(
                out / f"seed_{seed}.csv", index=False)
    utility = pd.concat([checked(path, "signed_utility.csv.gz") for path in current], ignore_index=True)
    cols = ["scope", "rate", "arm", "region"]
    utility.groupby([*cols, "file"])[["reference_mse", "twice_alignment", "energy", "updated_mse"]].mean(
        ).groupby(level=[0, 1, 2, 3]).mean().to_csv(out / "signed_utility.csv")
    curves(frame, out, 480, {"native", "frozen", "issued", *ARMS} & names)
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)),
                 sources={str(f.relative_to(ROOT.parent)): sha_file(f / "receipt.json")
                          for f in (*current, EXPERTS, *references)},
                 new_native_denoises=0, new_confirmation_opened=0)
    display = paired.query("checkpoint==480 and rate==0 and view=='full' and metric=='mse'")
    print(display[["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", nargs="+", type=int, choices=(42, 7, 109), default=[42])
    score(cli.parse_args().seeds)
