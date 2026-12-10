"""Draw all real leads for the matched two-center motion diagnostic."""

from motion_transfer import BASE, DRIVEN, OUT as FIT, ROOT

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_horizon_state import save_receipt
from score_components import checked

OUT = ROOT/"motion_figures"
LABELS = {
    "native":"Native DiPred",
    "simple_refit":"SimpleRes refit",
    BASE:"Frozen strong blend",
    f"{BASE}_local_motion":"Blend, local observed fit",
    f"{BASE}_global_motion":"Blend, source moving direction",
    "auxiliary_aligned":"Coarse auxiliary center",
    "auxiliary_aligned_local_motion":"Auxiliary, local observed fit",
    "auxiliary_aligned_window_motion":"Auxiliary, observed window fit",
}


def run():
    OUT.mkdir(exist_ok=True)
    fit = checked(FIT,"physical_leads.csv.gz")
    ref = DRIVEN/"42_240"
    previous = checked(ref,"physical_leads.csv.gz")
    existing = previous[previous.arm.isin(("native","simple_refit"))]
    table = pd.concat((fit[fit.arm.isin(LABELS)],existing),ignore_index=True)
    result = []
    for (scope,rate),q in table.groupby(["scope","rate"]):
        values = q.groupby(["arm","file","lead"]).mse.mean().groupby(level=["arm","lead"]).mean()
        frame = values.unstack("arm")
        render(frame,LABELS,OUT/f"{scope}_{rate}")
        result.append(frame.reset_index().assign(scope=scope,rate=rate))
    pd.concat(result,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    png = sorted(OUT.glob("*.png"))
    assert len(png)==8
    for path in png:
        with Image.open(path) as image:
            assert image.size==(1500,600)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),fit=sha_file(FIT/"receipt.json"),
                 reference=sha_file(ref/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
