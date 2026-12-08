"""Evaluate matched source and information controls on the same frozen issue."""

from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from diagonal_model import ARMS
from fit_diagonal_correction import ROOT, SHELF
from fit_dictionary import OUTPUT, STEPS
from fit_horizon_state import save_receipt
from fit_query_controls import OUT as QUERIES, MODES as QUERY_MODES
from fit_source_risk import MODES, OUT as RISK, POLICIES
from physical_scores import fit_scores
from score_components import checked
from score_decoder import fit_table
from score_diagonal import NAMES, curves
from score_dictionary import BASELINES
from score_medium import METRICS, phases
from score_supervised import later_only
from score_window import assert_common

NAMES.update(observed_motion="Past motion instead of auxiliaries", history_query="Historical query",
             fractional_diagonal_signed="Risk balanced with signed residual",
             fractional_diagonal_disagreement="Risk balanced without common residual",
             measured_diagonal_signed="Measured-only signed residual",
             measured_diagonal_disagreement="Measured-only forecast disagreement")


def run():
    out = ROOT / "score_controls"
    out.mkdir(exist_ok=True)
    old = SHELF / "42"
    anchor = OUTPUT / "42"
    legacy, _, _, refs = fit_table()
    frozen = checked(anchor, "physical_leads.csv.gz").query("arm in ['issued','frozen']")
    names = [f"{label}_{arm}" for label in POLICIES for arm in MODES]
    predictions = [checked(source, "physical_leads.csv.gz") for source in (old, anchor, RISK, QUERIES)]
    predictions[1] = frozen
    values = pd.concat((*predictions, legacy[legacy.arm.isin(BASELINES)]), ignore_index=True)
    assert_common(values)
    pairs = [(name, ref) for name in (*names, *QUERY_MODES) for ref in ("issued", "frozen", *BASELINES)]
    pairs += [(ARMS[3], name) for name in QUERY_MODES]
    pairs += [(f"{policy}_{mode}", mode) for policy in POLICIES for mode in MODES]
    pairs += [(f"{policy}_{MODES[0]}", f"{policy}_{MODES[1]}") for policy in POLICIES]
    score = pd.concat((fit_scores(values, pairs, STEPS), later_only(values, pairs)), ignore_index=True)
    score.to_csv(out / "paired.csv", index=False)
    file = phases(values)
    file.to_csv(out / "file_scores.csv", index=False)
    file.groupby(["scope", "rate", "arm", "checkpoint"])[list(METRICS)].mean().to_csv(out / "absolute_scores.csv")
    curve_members = {"native", "issued", ARMS[3], "fractional_diagonal_disagreement",
                     "measured_diagonal_disagreement", *QUERY_MODES}
    curves(values, out, STEPS[-1], curve_members)
    signed = pd.concat([checked(f, "signed_leads.csv.gz") for f in (old, RISK, QUERIES)], ignore_index=True)
    columns = ["reference_mse", "twice_alignment", "action_energy", "corrected_mse"]
    np.testing.assert_allclose(signed.reference_mse-signed.twice_alignment+signed.action_energy,
                               signed.corrected_mse, rtol=3e-6, atol=2e-9)
    signed.groupby(["scope", "rate", "arm", "file"])[columns].mean().groupby(level=[0, 1, 2]).mean().to_csv(
        out / "signed_utility.csv")
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)),
                 sources={str(f.relative_to(ROOT.parent)): sha_file(f / "receipt.json")
                          for f in (old, anchor, RISK, QUERIES, *refs)}, new_native_denoises=0,
                 new_confirmation_opened=0)
    wanted = ("issued", ARMS[3], *QUERY_MODES, "measured_diagonal_disagreement", "fractional_diagonal_disagreement")
    print(score.query("checkpoint==480 and view=='full' and rate==0 and metric=='mse'").query("reference in @wanted")[
        ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
