"""Plot physical MSE and Native-relative reductions for every scored lead."""

from fit_flux import BASE, DRIVEN, ROOT, STEPS

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_horizon_state import save_receipt
from score_components import checked

OUT = ROOT / "figures"
LABELS = {
    "native": "Native DiPred",
    "simple_refit": "SimpleRes refit",
    "pure_history": "Strict history",
    "matched_parallel": "Earlier matched direct",
    BASE: "Frozen strong blend",
    "observed_flux": "Aligned observed and Native flux",
    "time_mismatch": "Time-mismatched observed direction",
    "resolved_direction": "Matched resolved direction",
    "history_query": "Matched history flux query",
    "backtest_motion": "Matched backtest motion",
}


def run():
    fit = ROOT / "fits"
    reference = DRIVEN / "42_240"
    OUT.mkdir(exist_ok=True)
    old = checked(reference, "physical_leads.csv.gz")
    new = checked(fit, "physical_leads.csv.gz")
    external = set(LABELS).difference(new.arm.unique())
    data = pd.concat((new, old[old.arm.isin(external)]), ignore_index=True)
    results = []
    for step in STEPS:
        chosen = data[data.checkpoint.isin((0, step))]
        for (scope, rate), panel in chosen.groupby(["scope", "rate"]):
            lead = panel.groupby(["file", "arm", "lead"]).mse.mean().groupby(level=["arm", "lead"]).mean()
            points = lead.unstack("arm")
            render(points, LABELS, OUT / f"{scope}_{rate}_{step}")
            results.append(points.reset_index().assign(scope=scope, rate=rate, checkpoint=step))
    pd.concat(results, ignore_index=True).to_csv(OUT / "curves.csv", index=False)
    pictures = sorted(OUT.glob("*.png"))
    assert len(pictures) == 16
    for picture in pictures:
        with Image.open(picture) as img:
            assert img.size == (1500, 600)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), fit=sha_file(fit / "receipt.json"),
                 reference=sha_file(reference / "receipt.json"), new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    run()
