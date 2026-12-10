"""Score explicit Native-query interventions with the frozen add-back held fixed."""

import pandas as pd

from acquire_poitiers import sha_file
from fit_conditioned import ROOT
from fit_expert_query import ARMS, OUTPUT
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_medium import METRICS, phases
from score_window import assert_common


def run():
    prior = ROOT/"expert_fits"/"42"
    first = checked(OUTPUT,"physical_leads.csv.gz")
    full = checked(prior,"physical_leads.csv.gz")
    anchor_parity(first,full,"frozen","frozen")
    data = pd.concat((first,full[full.arm.eq("expert_aligned")]),ignore_index=True)
    assert_common(data)
    pairs = [(a,"frozen") for a in ("expert_aligned",*ARMS)]
    pairs.extend(("expert_aligned",a) for a in ARMS)
    summary = fit_scores(data,pairs,[240,480])
    out = ROOT/"score_query"
    out.mkdir(exist_ok=True)
    summary.to_csv(out/"paired.csv",index=False)
    file_scores = phases(data)
    file_scores.to_csv(out/"file_scores.csv",index=False)
    file_scores.groupby(["scope","arm","rate","checkpoint"])[list(METRICS)].mean().to_csv(
        out/"absolute_scores.csv")
    terms = checked(OUTPUT,"signed_utility.csv.gz")
    terms.groupby(["scope","rate","arm","region","file"])[["reference_mse","twice_alignment","energy","updated_mse"]].mean().groupby(
        level=[0,1,2,3]).mean().to_csv(out/"signed_utility.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 sources={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (OUTPUT,prior)},
                 new_native_denoises=0,new_confirmation_opened=0)
    q = summary.query("checkpoint==480 and metric=='mse' and view=='full' and rate==0 and arm=='expert_aligned'")
    print(q[["scope","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
