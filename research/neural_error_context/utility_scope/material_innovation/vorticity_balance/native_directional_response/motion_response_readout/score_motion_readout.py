"""Record full-frame held metrics and grouped contrasts for the learned transport readout."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt,verify
from fit_motion_readout import ANCHOR_LABEL,ARMS,OUT,ROOT,STEPS
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_dictionary import NAMES,curves
from score_direction_panel import OUT as PREVIOUS
from score_medium import METRICS,phases
from score_supervised import later_only

DEST = ROOT/"scores_42"
REFERENCES = (ANCHOR_LABEL,"native","simple_refit","native_neural","history_neural",
              "source_lead_blend","empirical_replayed")


def run():
    trained = OUT/"42"
    fit = verify(trained)
    assert fit["updates"]==5760 and len(fit["products_by_fit"])==12
    values = checked(trained,"physical_leads.csv.gz")
    old = checked(PREVIOUS,"physical_leads.csv.gz")
    anchor_parity(values,old,ANCHOR_LABEL,ANCHOR_LABEL)
    assert values.groupby(["fold","file","boundary","rate","arm","checkpoint"]).lead.nunique().eq(20).all()
    official,_,_,identity = fit_table()
    ordinary = official[official.scope.eq("measured_original") & official.arm.isin(REFERENCES[3:])]
    full = pd.concat((values,old[old.arm.isin(REFERENCES[1:3])],ordinary),ignore_index=True)
    comparisons = [(k,j) for k in ARMS for j in REFERENCES]
    comparisons.extend((ARMS[0],j) for j in ARMS[1:])
    stats = pd.concat((fit_scores(full,comparisons,STEPS),later_only(full,comparisons)),ignore_index=True)
    file = phases(full)
    signed = checked(trained,"action_leads.csv.gz")
    np.testing.assert_allclose(signed.reference_mse-signed.twice_alignment+signed.action_energy,
                               signed.corrected_mse,rtol=3e-6,atol=2e-9)
    cols = ["reference_mse","twice_alignment","action_energy","corrected_mse"]
    parts = (("full",signed),("first",signed[signed.lead.eq(1)]),
             ("early5",signed[signed.lead.le(5)]),("late5",signed[signed.lead.ge(16)]))
    disposition = [q.groupby(["arm","rate","file"])[cols].mean().groupby(level=["arm","rate"]).mean().assign(region=name)
                   for name,q in parts]
    DEST.mkdir(exist_ok=True)
    stats.to_csv(DEST/"paired.csv",index=False)
    file.to_csv(DEST/"file_scores.csv",index=False)
    file.groupby(["scope","rate","arm","checkpoint"])[list(METRICS)].mean().to_csv(DEST/"physical_mse.csv")
    pd.concat(disposition).to_csv(DEST/"direction_summary.csv")
    NAMES.update(propagated="Learned propagated motion",raw_motion="Learned unpropagated motion",
                 shifted="Learned misplaced response",free="Learned free increment")
    curves(full,DEST,480,{*ARMS,*REFERENCES[:4]})
    assert all(Image.open(p).size==(1500,600) for p in DEST.glob("*.png"))
    save_receipt(DEST,"receipt.json",code=sha_file(Path(__file__)),fit=sha_file(trained/"receipt.json"),
                 earlier=sha_file(PREVIOUS/"receipt.json"),references=[sha_file(p/"receipt.json") for p in identity],
                 new_native_denoises=0,new_confirmation_opened=0)
    mask = stats.reference.isin([ANCHOR_LABEL,*ARMS[1:]])
    print(stats[mask].query("rate==0 and view=='full' and metric=='mse'")
          [["checkpoint","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
