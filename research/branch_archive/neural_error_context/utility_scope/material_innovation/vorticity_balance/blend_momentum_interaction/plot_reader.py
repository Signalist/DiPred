"""Draw the complete physical lead curves of the learned coefficient readout."""

from fit_reader import ARMS, BASE, DRIVEN, ROOT, STEPS

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_horizon_state import save_receipt
from score_components import checked

OUT = ROOT / "reader_figures"
LABELS = {
    "native": "Native DiPred",
    "simple_refit": "SimpleRes refit",
    "pure_history": "Strict history",
    "matched_parallel": "Earlier matched direct",
    BASE: "Frozen blend",
    "signed_support": "Signed observed alignment",
    "mismatched_support": "Matched wrong order",
    "unsigned_support": "Unsigned observed alignment",
    "motion_support": "Matched observed motion",
}


def run():
    OUT.mkdir(exist_ok=True)
    training = ROOT / "reader_fit"
    reference = DRIVEN / "42_240"
    new = checked(training, "physical_leads.csv.gz")
    old = checked(reference, "physical_leads.csv.gz")
    refs = set(LABELS)-set(ARMS)-{BASE}
    data = pd.concat((new,old[old.arm.isin(refs)]),ignore_index=True)
    frames = []
    for step in STEPS:
        points = data[data.checkpoint.isin((0,step))]
        for (scope,rate), q in points.groupby(["scope","rate"]):
            per_file = q.groupby(["file","arm","lead"]).mse.mean()
            curves = per_file.groupby(level=["arm","lead"]).mean().unstack("arm")
            render(curves,LABELS,OUT/f"{scope}_{rate}_{step}")
            frames.append(curves.reset_index().assign(scope=scope,rate=rate,checkpoint=step))
    pd.concat(frames,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    plots = sorted(OUT.glob("*.png"))
    assert len(plots)==16
    for file in plots:
        with Image.open(file) as figure:
            assert figure.size==(1500,600)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),fit=sha_file(training/"receipt.json"),
                 reference=sha_file(reference/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
