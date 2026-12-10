"""Plot every scored lead of the matched residual-exchange screen."""

from fit_exchange import ARMS, BASE, DRIVEN, ROOT, STEPS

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
    BASE: "Frozen strong blend",
    "matched_parallel": "Earlier matched direct",
    "exchange_recurrent": "Learned exchange",
    "same_sign_recurrent": "Same-sign local update",
    "exchange_parallel": "Parallel exchange",
    "exchange_motion": "Recurrent exchange with matched motion",
}


def run():
    OUT.mkdir(exist_ok=True)
    fit = ROOT / "fits"
    old = DRIVEN / "42_240"
    new = checked(fit, "physical_leads.csv.gz")
    previous = checked(old, "physical_leads.csv.gz")
    comparisons = set(LABELS) - set(ARMS) - {BASE}
    data = pd.concat((new, previous[previous.arm.isin(comparisons)]), ignore_index=True)
    curves = []
    for step in STEPS:
        active = data[data.checkpoint.isin((0, step))]
        for (scope, rate), panel in active.groupby(["scope", "rate"]):
            per_file = panel.groupby(["arm", "lead", "file"]).mse.mean()
            by_lead = per_file.groupby(level=["arm", "lead"]).mean().unstack("arm")
            assert by_lead.index.tolist() == list(range(1, 21))
            render(by_lead, LABELS, OUT / f"{scope}_{rate}_{step}")
            curves.append(by_lead.reset_index().assign(scope=scope, rate=rate, checkpoint=step))
    pd.concat(curves, ignore_index=True).to_csv(OUT / "curves.csv", index=False)
    figures = sorted(OUT.glob("*.png"))
    assert len(figures) == 16
    for path in figures:
        with Image.open(path) as image:
            assert image.size == (1500, 600)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), fit=sha_file(fit / "receipt.json"),
                 reference=sha_file(old / "receipt.json"),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    run()
