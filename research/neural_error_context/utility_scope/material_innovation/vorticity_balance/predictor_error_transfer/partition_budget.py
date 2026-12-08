"""Quantify the maximum full-window gain available from a perfect first frame."""

from fit_driven import BASE

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_aux_pair import ROOT
from fit_horizon_state import save_receipt
from fit_lead_partition import OUT
from score_components import checked

OUTPUT = ROOT/"lead_one_budget"


def run():
    OUTPUT.mkdir(exist_ok=True)
    raw = checked(OUT,"physical_leads.csv.gz")
    selection = raw[(raw.arm.eq(BASE)) | (raw.arm.eq("separate_first") & raw.checkpoint.eq(240))]
    key = ["scope","group","file","rate"]
    ids = [*key,"arm"]
    per_lead = selection.groupby([*ids,"lead"]).mse.mean()
    wide = per_lead.unstack("arm")
    assert wide.notna().all().all() and (wide.groupby(level=key).size()==20).all()
    all_risk = wide.groupby(level=key).sum()
    early = wide.xs(1,level="lead")
    rest = all_risk-early
    components = pd.DataFrame(dict(total=all_risk[BASE],candidate=all_risk.separate_first,first=early[BASE],
                                   first_saved=early[BASE]-early.separate_first,
                                   rest_saved=rest[BASE]-rest.separate_first))
    main = fractions(components).reset_index()
    # The registered rate score forms a ratio of file-average risks within each rate.
    rate = fractions(components.groupby(level=["scope","rate"]).mean())
    summary = rate.groupby(level="scope").mean()
    official = checked(OUT,"paired.csv").query(
        'view=="full" and arm=="separate_first" and reference==@BASE and checkpoint==240 and rate==0 and metric=="mse"'
    ).set_index("scope")
    np.testing.assert_allclose(summary.full_pct,official.effect_pct,rtol=0,atol=2e-12)
    summary.to_csv(OUTPUT/"summary.csv")
    rate.to_csv(OUTPUT/"by_rate.csv")
    main.to_csv(OUTPUT/"by_file_rate.csv",index=False)
    save_receipt(OUTPUT,"receipt.json",code=sha_file(__file__),source=sha_file(OUT/"receipt.json"),
                 first_perfect_bound_only=True,new_native_denoises=0,new_confirmation_opened=0)
    print(summary.round(7).to_string())


def fractions(d):
    total = d.total
    table = pd.DataFrame(dict(reference_mse=total/20,candidate_mse=d.candidate/20,
                               baseline_lead_one_share_pct=100*d["first"]/total,
                               lead_one_contribution_pp=100*d.first_saved/total,
                               leads_2_20_contribution_pp=100*d.rest_saved/total,
                               full_pct=100*(total-d.candidate)/total))
    np.testing.assert_allclose(table.full_pct,table.lead_one_contribution_pp+table.leads_2_20_contribution_pp,
                               rtol=0,atol=2e-14)
    return table


if __name__=="__main__":
    run()
