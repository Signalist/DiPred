"""Join identical windows, keep physical scores, and render all twenty evaluated leads."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from dynamic_model import MODES
from fit_dictionary import OUTPUT as DICTIONARY, STEPS
from fit_dynamics import OUT, ROOT, SPAN
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_dictionary import BASELINES, NAMES, curves
from score_medium import METRICS, phases
from score_supervised import later_only
from score_window import assert_common

NAMES.update(
    span_anchor="Frozen learned combination",
    issued_experts="Frozen expert mixture",
    exact_recurrent="Zero-mean orthogonal recurrence",
    exact_parallel="Zero-mean orthogonal parallel",
    exact_mispaired="Mispaired observed error",
    exact_disagreement="Disagreement only",
    orthogonal_recurrent="Orthogonal recurrence with free mean",
    span_plus_orth="Previously trained orthogonal increment",
    native_neural="Strong direct neural",
)

REFERENCES = (*BASELINES, "empirical_replayed", "issued_experts", "span_anchor",
              "span_plus_orth", "span_plus_demeaned_orth")


def run(seeds):
    fits = [OUT / str(seed) for seed in seeds]
    learned = [checked(path, "physical_leads.csv.gz") for path in fits]
    frozen = checked(SPAN, "physical_leads.csv.gz")
    dictionary = DICTIONARY / "42"
    previous = checked(dictionary, "physical_leads.csv.gz")
    composition = SPAN.parent / "subspace_composition"
    comparison = checked(composition, "physical_leads.csv.gz")
    legacy, _, _, paths = fit_table()
    for data in learned:
        anchor_parity(data, frozen.query("checkpoint==480"), "span_anchor", "span_trained")
        anchor_parity(data, previous, "issued_experts", "issued")
    baselines = pd.concat((
        comparison[comparison.arm.isin(REFERENCES)].assign(checkpoint=0),
        legacy[legacy.arm.isin(REFERENCES)],
    ), ignore_index=True)
    values = pd.concat((*learned, baselines), ignore_index=True)
    assert_common(values)
    names = set(values.arm)
    assert set(REFERENCES) <= names
    pairs = [(arm, ref) for arm in MODES for ref in REFERENCES]
    pairs += [(MODES[0], arm) for arm in MODES[1:]]
    pairs += [("span_anchor", "issued_experts")]
    out = ROOT / ("score_" + "_".join(map(str, seeds)))
    out.mkdir(exist_ok=True)
    score = pd.concat((fit_scores(values, pairs, STEPS), later_only(values, pairs)), ignore_index=True)
    score.to_csv(out / "paired.csv", index=False)
    physical = phases(values)
    physical.to_csv(out / "file_scores.csv", index=False)
    physical.groupby(["scope", "rate", "arm", "checkpoint"])[list(METRICS)].mean().to_csv(
        out / "absolute_scores.csv")
    for seed, data in zip(seeds, learned):
        own = pd.concat((data, baselines), ignore_index=True)
        pd.concat((fit_scores(own, pairs, STEPS), later_only(own, pairs)), ignore_index=True).to_csv(
            out / f"seed_{seed}.csv", index=False)
    effects = pd.concat([checked(path, "signed_leads.csv.gz") for path in fits], ignore_index=True)
    np.testing.assert_allclose(effects.reference_mse-effects.twice_alignment+effects.action_energy,
                               effects.corrected_mse, rtol=3e-6, atol=2e-9)
    metrics = ["reference_mse", "twice_alignment", "action_energy", "corrected_mse"]
    groups = ["scope", "rate", "arm", "seed"]
    regions = (("full", effects), ("early5", effects[effects.lead.le(5)]),
               ("late5", effects[effects.lead.ge(16)]))
    parts = [group.groupby(groups+["file"])[metrics].mean().groupby(level=groups).mean().assign(region=name)
             for name, group in regions]
    pd.concat(parts).to_csv(out / "signed_utility.csv")
    curves(values, out, 480, {"native", "simple_refit", "native_neural", "issued_experts", "span_anchor",
                              "span_plus_orth", "exact_recurrent", "exact_parallel", "orthogonal_recurrent"})
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)),
                 sources={str(path.relative_to(ROOT.parent)): sha_file(path / "receipt.json")
                          for path in (*fits, SPAN, dictionary, composition, *paths)},
                 new_native_denoises=0, new_confirmation_opened=0)
    selection = score.query("view=='full' and rate==0 and checkpoint==480 and reference=='span_anchor'")
    print(selection[selection.metric.isin(("mse", "dynamic", "lag1", "lag4"))][
        ["scope", "arm", "metric", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False),
        flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", choices=(42, 7, 109), type=int, default=[42], nargs="+")
    run(cli.parse_args().seeds)
