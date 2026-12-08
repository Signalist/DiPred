"""Score recurring rotation against both the parallel state and frozen strong points."""

import argparse
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_dictionary import OUTPUT, ROOT, STEPS
from fit_horizon_state import save_receipt
from fit_recurrent_rotation import SHELF
from physical_scores import fit_scores
from recurrent_rotation import MODES
from score_components import checked
from score_decoder import fit_table
from score_dictionary import BASELINES, NAMES, curves
from score_medium import METRICS, phases
from score_window import assert_common

NAMES.update(recurrent_one="One-state recurrence", recurrent_four="Four-state recurrence",
             parallel_state="Parallel full prefix")


def run(seeds):
    matches = [SHELF / str(seed) for seed in seeds]
    inputs = [checked(path, "physical_leads.csv.gz") for path in matches]
    source = OUTPUT / "42"
    frozen = checked(source, "physical_leads.csv.gz")
    legacy, _, _, reference_paths = fit_table()
    baselines = pd.concat((frozen[frozen.arm.isin(("issued", "frozen", "free_tangent", "amplitude_only"))],
                           legacy[legacy.arm.isin(BASELINES)]), ignore_index=True)
    combined = pd.concat((*inputs, baselines), ignore_index=True)
    assert_common(combined)
    refs = ("issued", "frozen", "free_tangent", "amplitude_only", *BASELINES)
    pairs = [(mode, ref) for mode in MODES for ref in refs]
    pairs.extend((mode, "parallel_state") for mode in MODES[1:])
    pairs.append(("recurrent_four", "recurrent_one"))
    out = ROOT / ("score_recurrence_" + "_".join(map(str, seeds)))
    out.mkdir(exist_ok=True)
    table = fit_scores(combined, pairs, STEPS)
    table.to_csv(out / "paired.csv", index=False)
    per_file = phases(combined)
    per_file.to_csv(out / "file_scores.csv", index=False)
    per_file.groupby(["scope", "rate", "arm", "checkpoint"])[list(METRICS)].mean().to_csv(
        out / "absolute_scores.csv")
    curves(combined, out, 480, {"native", "issued", "free_tangent", *MODES})
    if len(seeds)>1:
        for seed, value in zip(seeds, inputs):
            fit_scores(pd.concat((value, baselines), ignore_index=True), pairs, [480]).to_csv(
                out / f"seed_{seed}.csv", index=False)
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)),
                 sources={str(path.relative_to(ROOT.parent)): sha_file(path / "receipt.json")
                          for path in (*matches, source, *reference_paths)},
                 new_native_denoises=0, new_confirmation_opened=0)
    main = table.query("view=='full' and rate==0 and metric=='mse' and checkpoint==480")
    show = main[main.reference.isin(("issued", "free_tangent", "parallel_state", "recurrent_one"))]
    print(show[["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=(42, 7, 109), default=[42], nargs="+")
    run(parser.parse_args().seeds)
