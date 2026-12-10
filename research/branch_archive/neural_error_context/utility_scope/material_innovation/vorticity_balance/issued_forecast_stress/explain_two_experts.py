"""Decompose the improvement of a fixed average without rereading held future fields."""

from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from score_components import checked

ROOT = Path(__file__).resolve().parent / "two_forecasts"
MODELS = ("native_neural", "history_neural", "average", "source_lead_blend", "signed_mix", "motion_mix")
METRICS = ("mse", "early5", "late5", "mean_field", "dynamic", "lag1", "lag4")


def run():
    original = ROOT / "42_960"
    out = ROOT / "algebra"
    out.mkdir(exist_ok=True, parents=True)
    files = {}
    for name, source in (("held_originals", original), ("old_poitiers", ROOT / "facility" / "poitiers")):
        raw = checked(source, "physical_leads.csv.gz")
        active = raw[raw.arm.isin(MODELS) & raw.checkpoint.isin((0, 960))]
        keys = ["scope", "group", "file"]
        if active.rate.notna().all():
            keys.append("rate")
        risk = active.groupby(keys + ["arm"])[list(METRICS)].mean().stack().unstack("arm")
        risk.index = risk.index.set_names("metric", level=-1)
        a, h, avg = (risk[p] for p in MODELS[:3])
        mean_penalty = .5 * (h - a)
        separation = .5 * (a + h) - avg
        covariance = 2 * avg - .5 * (a + h)
        assert separation.min() >= -1e-9
        rho = covariance / np.sqrt(a * h)
        assert rho.abs().max() < 1.0001
        risk = risk.assign(history_penalty=mean_penalty, separation_gain=separation,
                           error_inner_product=covariance, error_cosine=rho)
        risk["average_net_gain"] = risk["native_neural"] - risk["average"]
        risk["source_gain_beyond_average"] = risk["average"] - risk["source_lead_blend"]
        risk["signed_gain_beyond_average"] = risk["average"] - risk["signed_mix"]
        np.testing.assert_allclose(risk["average_net_gain"], separation - mean_penalty, atol=1e-14)
        risk.to_csv(out / f"{name}_file.csv")
        dims = ["scope", "metric"] + (["rate"] if "rate" in keys else [])
        risk.groupby(level=dims).mean().to_csv(out / f"{name}_summary.csv")
        files[name] = sha_file(source / "receipt.json")
    save_receipt(out, "receipt.json", code=sha_file(__file__), sources=files,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    run()
