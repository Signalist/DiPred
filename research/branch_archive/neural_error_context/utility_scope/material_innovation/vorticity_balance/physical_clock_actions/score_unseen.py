"""Compare same-frame and common-time scores after one-cadence supervision."""

import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_unseen_cadence import CASES,OUTPUT,ROOT
from physical_scores import fit_scores
from score_components import checked
from score_decoder import fit_table
from score_direction_readout import NAMES,curves
from score_medium import METRICS,phases
from score_window import assert_common


def run():
    initial,_,_,refs = fit_table()
    baseline = initial[initial.arm.isin(("native","simple_refit","fine_actual","source_lead_blend"))]
    raw = checked(OUTPUT,"physical_leads.csv.gz")
    data = pd.concat((raw,baseline),ignore_index=True)
    assert_common(data)
    arms = [n for n,_,_ in CASES]
    contrasts = [(x,"frozen") for x in arms]
    contrasts += [(f"intrinsic_{key}",f"native_{key}") for key in ("fast","slow")]
    for m in arms:
        contrasts.extend((m,b) for b in ("native","simple_refit","fine_actual") if b in set(data.arm))
    out = ROOT/"score_unseen"
    out.mkdir(exist_ok=True)
    table = fit_scores(data,contrasts,[240,480])
    source_rate = {arm:r for arm,r,_ in CASES}
    table["training_rate"] = table.arm.map(source_rate)
    table["held_cadence"] = table.rate.ne(table.training_rate)&table.rate.ne(0)
    table.to_csv(out/"paired.csv",index=False)
    original = phases(data)
    original.to_csv(out/"file_scores.csv",index=False)
    original.groupby(["scope","arm","rate","checkpoint"])[list(METRICS)].mean().to_csv(
        out/"absolute_scores.csv")
    NAMES.update(frozen="Frozen inverse MSE",native_fast="Fast-only supervision, physical clock",
                 native_slow="Slow-only supervision, physical clock",intrinsic_fast="Fast-only supervision, intrinsic clock",
                 intrinsic_slow="Slow-only supervision, intrinsic clock")
    curves(data,out,480,{"native","frozen",*arms})
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 sources={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (OUTPUT,*refs)},
                 new_native_denoises=0,new_confirmation_opened=0)
    sample = table.query("metric=='mse' and checkpoint==480 and held_cadence and reference in ['native_fast','native_slow','frozen']")
    print(sample[["scope","view","rate","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
