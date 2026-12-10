"""Pair a correction on the strongest fixed blend with the actual unchanged blend."""

from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_window import assert_common

ROOT = Path(__file__).resolve().parent
ARMS = ("signed_mix", "motion_mix", "free_vector")


def run():
    raw = ROOT / "blend_increment" / "42_480"
    prior = ROOT / "two_forecasts" / "42_960"
    x = checked(raw, "physical_leads.csv.gz")
    old = checked(prior, "physical_leads.csv.gz")
    keys = ["scope", "group", "file", "boundary", "rate", "seed", "lead"]
    a = x.query("arm=='source_lead_blend'").set_index(keys).mse.sort_index()
    b = old.query("arm=='source_lead_blend'").set_index(keys).mse.sort_index()
    pd.testing.assert_index_equal(a.index, b.index)
    np.testing.assert_allclose(a, b, rtol=3e-5, atol=1e-8)
    data = pd.concat((x, old[old.arm.isin(("native", "native_neural", "history_neural", "average"))]),
                     ignore_index=True)
    assert_common(data)
    out = ROOT / "blend_increment" / "score"
    out.mkdir(exist_ok=True, parents=True)
    pairs = [(k, "source_lead_blend") for k in ARMS] + [("signed_mix", k) for k in ARMS[1:]]
    p = fit_scores(data, pairs, [240, 480])
    p.to_csv(out / "paired.csv", index=False)
    NAMES.update(source_lead_blend="Frozen source-fitted blend", signed_mix="Signed increment",
                 motion_mix="Matched motion increment", free_vector="Free-vector increment")
    curves(data, out, 480, {"native", "source_lead_blend", *ARMS})
    save_receipt(out, "receipt.json", code=sha_file(__file__), fit=sha_file(raw / "receipt.json"),
                 baseline=sha_file(prior / "receipt.json"), new_native_denoises=0, new_confirmation_opened=0)
    print(p.query("metric=='mse' and rate==0 and view=='full' and checkpoint==480")[
        ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]
    ].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
