"""Measure the effect of source coverage with fixed grids, target panels and update count."""

import pandas as pd

from acquire_poitiers import sha_file
from fit_fine_coverage import ROOT, ROLES
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_direction_readout import NAMES, curves
from score_medium import METRICS, phases
from score_window import assert_common


def run():
    source = ROOT/"coverage"
    trials = checked(source,"physical_leads.csv.gz")
    base, _, points, parents = fit_table()
    anchor_parity(trials,base,"frozen","frozen")
    include = ("fine_actual","native","simple_refit","native_neural","history_neural",
               "source_lead_blend","published_fforma6")
    data = pd.concat((trials,base[base.arm.isin(include)]),ignore_index=True)
    assert_common(data)
    arms = [f"source_{role}" for role in ROLES]
    pairs = [(a,b) for a in arms for b in ("frozen","fine_actual")]
    pairs += [("source_mixed",a) for a in ("source_measured","source_numerical","native","simple_refit")]
    summary = fit_scores(data,pairs,points)
    out = ROOT/"score_coverage"
    out.mkdir(exist_ok=True)
    summary.to_csv(out/"paired.csv",index=False)
    times = phases(data)
    times.to_csv(out/"file_scores.csv",index=False)
    times.groupby(["scope","arm","rate","checkpoint"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    NAMES.update(frozen="Frozen inverse MSE", source_measured="Measured source", source_numerical="Numerical source",
                 source_mixed="Balanced measured and numerical sources")
    curves(data,out,480,{"native","frozen",*arms})
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 sources={str(x.relative_to(ROOT.parent)):sha_file(x/"receipt.json") for x in (source,*parents)},
                 new_native_denoises=0,new_confirmation_opened=0)
    main = summary.query("checkpoint==480 and view=='full' and rate==0 and metric=='mse' and reference=='frozen'")
    print(main[["scope","arm","effect_pct","group_lo","group_hi"]].round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
