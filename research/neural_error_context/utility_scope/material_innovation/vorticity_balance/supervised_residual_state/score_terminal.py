"""Evaluate terminal probes against equal-energy mismatches and physical queries."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_dictionary import OUTPUT, STEPS
from fit_horizon_state import save_receipt
from fit_supervised import ROOT, SHELF
from fit_terminal import OUT
from physical_scores import fit_scores
from score_components import checked
from score_decoder import fit_table
from score_dictionary import NAMES, curves
from score_supervised import later_only, state_tables
from score_window import assert_common
from terminal_state import ARMS

for a in ARMS:
    NAMES[a+"_previous"] = {
        "terminal_aligned": "Aligned terminal state",
        "terminal_mispaired": "Mispaired terminal state",
        "terminal_physical": "Physical terminal forecast",
    }[a]


def run():
    root = ROOT / "score_terminal"
    root.mkdir(exist_ok=True)
    tail = checked(OUT, "physical_leads.csv.gz")
    fixed_path = OUTPUT / "42"
    fixed = checked(fixed_path, "physical_leads.csv.gz").query("arm in ['issued','frozen']")
    previous = SHELF / "42"
    fitted = checked(previous, "physical_leads.csv.gz").query("arm=='probe_previous_lag_supervised'")
    prior, _, _, refs = fit_table()
    values = pd.concat((tail, fixed, fitted, prior.query("arm=='native'")), ignore_index=True)
    assert_common(values)
    pairs = [(a+"_"+mode, "issued") for a in ARMS for mode in ("previous", "current")]
    pairs.extend((ARMS[0]+"_"+mode, a+"_"+mode) for a in ARMS[1:] for mode in ("previous", "current"))
    pairs.append((ARMS[0]+"_previous", "probe_previous_lag_supervised"))
    scores = pd.concat((fit_scores(values, pairs, STEPS), later_only(values, pairs)), ignore_index=True)
    scores.to_csv(root / "paired.csv", index=False)
    state = state_tables([OUT], root, ARMS)
    curves(values, root, 480, {"native", "issued", *(a+"_previous" for a in ARMS)})
    save_receipt(root, "receipt.json", code=sha_file(Path(__file__)),
                 sources={str(p.relative_to(ROOT.parent)): sha_file(p / "receipt.json")
                          for p in (OUT, previous, fixed_path, *refs)}, new_native_denoises=0,
                 new_confirmation_opened=0)
    print(scores.query("view=='full' and rate==0 and checkpoint==480 and metric=='mse'")[
        ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False), flush=True)
    print(state.query("rate==0 and checkpoint==480")[["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
