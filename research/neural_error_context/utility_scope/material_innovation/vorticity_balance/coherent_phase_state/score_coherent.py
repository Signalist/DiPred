"""Score both checkpoints with the fixed full-window development protocol."""

from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_broad_coverage import ANCHOR_LABEL, OUT as BROAD
from fit_coherent import OUT, ROOT
from fit_horizon_state import save_receipt
from fit_pair_correction import OUT as PAIRED
from phase_readout import ARMS
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_dictionary import BASELINES, NAMES, curves
from score_medium import METRICS, phases
from score_supervised import later_only
from score_window import assert_common

OUTPUT = ROOT/"scores_42"
STOCK = ("wide_dose_paired_error","wide_dose_direct")
REFERENCES = (*BASELINES,"span_anchor","empirical_replayed",*STOCK,ANCHOR_LABEL)


def run():
    fit, prior, paired = OUT/"42", BROAD/"42", PAIRED/"42"
    estimates = checked(fit,"physical_leads.csv.gz")
    existing = checked(prior,"physical_leads.csv.gz")
    anchor_parity(estimates,existing,ANCHOR_LABEL,ANCHOR_LABEL)
    references = checked(paired,"physical_leads.csv.gz").query("arm=='span_anchor'")
    official,_,_,sources = fit_table()
    values = pd.concat((estimates,references,official[official.arm.isin(REFERENCES)],
                        existing[existing.arm.isin(STOCK)]),ignore_index=True)
    assert_common(values)
    pairs = [(a,b) for a in ARMS for b in REFERENCES]
    pairs.extend((ARMS[0],b) for b in ARMS[1:])
    scores = pd.concat((fit_scores(values,pairs,(240,480)),later_only(values,pairs)),ignore_index=True)
    file = phases(values)
    signed = checked(fit,"signed_leads.csv.gz")
    np.testing.assert_allclose(signed.reference_mse-signed.twice_alignment+signed.action_energy,
                               signed.corrected_mse,rtol=3e-6,atol=2e-9)
    fields = ["reference_mse","twice_alignment","action_energy","corrected_mse"]
    grouping = ["scope","rate","arm"]
    windows = (("full",signed),("first",signed[signed.lead.eq(1)]),
               ("early5",signed[signed.lead.le(5)]),("late5",signed[signed.lead.ge(16)]))
    utility = [s.groupby(grouping+["file"])[fields].mean().groupby(level=grouping).mean().assign(region=k)
               for k,s in windows]
    OUTPUT.mkdir(exist_ok=True)
    scores.to_csv(OUTPUT/"paired.csv",index=False)
    file.to_csv(OUTPUT/"file_scores.csv",index=False)
    file.groupby(["scope","rate","arm","checkpoint"])[list(METRICS)].mean().to_csv(OUTPUT/"absolute_scores.csv")
    pd.concat(utility).to_csv(OUTPUT/"signed_utility.csv")
    NAMES.update(coarse_phase="Shared phase",fine_phase="Local fine phase",coarse_rotated="Rotated phase",
                 coarse_direct="Shared phase without signed context",wide_dose_paired_error="Free increment")
    curves(values,OUTPUT,480,{"native","simple_refit","span_anchor",ANCHOR_LABEL,*ARMS,*STOCK[:1]})
    used = {str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in sources}
    used.update(phase=sha_file(fit/"receipt.json"),broad=sha_file(prior/"receipt.json"),
                span=sha_file(paired/"receipt.json"))
    save_receipt(OUTPUT,"receipt.json",code=sha_file(Path(__file__)),references=used,
                 new_native_denoises=0,new_confirmation_opened=0)
    restricted = scores.query("scope=='measured_original' and rate==0 and view=='full' and checkpoint==480 "
                              "and metric in ['mse','first','dynamic','lag1','lag4']")
    keep = restricted.reference.isin((ANCHOR_LABEL,*ARMS,"wide_dose_paired_error"))
    print(restricted[keep][["arm","reference","metric","effect_pct","group_lo","group_hi"]]
          .round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
