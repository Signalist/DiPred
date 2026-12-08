"""Plot physical MSE and correction rate for each issued lead and cadence."""

from fit_driven import OUT as DRIVEN

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_common_coordinate import OUT as FIT, ROOT
from fit_horizon_state import save_receipt
from frozen_blend import BASE
from score_components import checked

OUT = ROOT / "figures"
LABELS = {
    "native": "Native DiPred",
    "simple_refit": "SimpleRes refit",
    "pure_history": "Strict history",
    BASE: "Frozen strong blend",
    "readout_direct": "Direct residual readout",
    "rollout_residual": "Residual rollout",
    "rollout_physical": "Physical velocity rollout",
    "rollout_motion": "Physical rollout with matched motion",
}


def run():
    OUT.mkdir(exist_ok=True)
    fitted = checked(FIT, "physical_leads.csv.gz")
    references = checked(DRIVEN / "42_240", "physical_leads.csv.gz")
    references = references[references.arm.isin({"native", "simple_refit", "pure_history"})]
    data = pd.concat((fitted, references), ignore_index=True)
    curves = []
    figures = []
    for (scope, rate), rows in data.groupby(["scope", "rate"]):
        per_file = rows.groupby(["arm", "lead", "file"]).mse.mean()
        by_lead = per_file.groupby(level=["arm", "lead"]).mean().unstack("arm")
        stem = OUT / f"{scope}_{rate}"
        render(by_lead, LABELS, stem)
        curves.append(by_lead.reset_index().assign(scope=scope, rate=rate))
        figures.extend(stem.with_name(f"{stem.name}_{metric}.png")
                       for metric in ("mse", "correction"))
    pd.concat(curves, ignore_index=True).to_csv(OUT / "curves.csv", index=False)
    assert len(figures) == 8
    for figure in figures:
        with Image.open(figure) as image:
            assert image.size == (1500, 600)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__),
                 fit=sha_file(FIT / "receipt.json"),
                 reference=sha_file(DRIVEN / "42_240" / "receipt.json"),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    run()
