"""Score observation-end continuity against matched and unconstrained oscillator readouts."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_boundary_oscillator import ANCHOR_LABEL,ARMS,FIXED,OUT,ROOT,STEPS
from fit_dynamic_oscillator import EMPIRICAL,OUT as BASIC
from fit_horizon_state import save_receipt,verify
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_dictionary import NAMES,curves
from score_direction_panel import OUT as PREVIOUS
from score_medium import METRICS,phases
from score_supervised import later_only

REFERENCES=(ANCHOR_LABEL,EMPIRICAL,FIXED,"oscillator","native","simple_refit","native_neural",
            "history_neural","source_lead_blend","empirical_replayed")


def run():
    trained,basic=OUT/"42",BASIC/"42"
    fit=verify(trained)
    assert len(fit["products_by_fit"])==12 and fit["updates"]==5760
    a=checked(trained,"physical_leads.csv.gz")
    b=checked(basic,"physical_leads.csv.gz")
    anchor_parity(a,b,ANCHOR_LABEL,ANCHOR_LABEL)
    anchor_parity(a,b,EMPIRICAL,EMPIRICAL)
    previous=checked(PREVIOUS,"physical_leads.csv.gz")
    official,_,_,identity=fit_table()
    official=official[official.scope.eq("measured_original")&official.arm.isin(REFERENCES[6:])]
    frame=pd.concat((a,b[b.arm.eq("oscillator")],previous[previous.arm.isin(REFERENCES[4:6])],official),ignore_index=True)
    pairs=[(arm,reference) for arm in ARMS for reference in REFERENCES]
    pairs.extend(("anchored",k) for k in ARMS[1:])
    pairs.extend((a,b) for a,b in ((FIXED,ANCHOR_LABEL),(FIXED,EMPIRICAL)))
    stats=pd.concat((fit_scores(frame,pairs,STEPS),later_only(frame,pairs)),ignore_index=True)
    file=phases(frame)
    energy=checked(trained,"action_leads.csv.gz")
    np.testing.assert_allclose(energy.reference_mse-energy.twice_alignment+energy.action_energy,
                               energy.corrected_mse,rtol=3e-6,atol=2e-9)
    values=["reference_mse","twice_alignment","action_energy","corrected_mse"]
    summary=[z.groupby(["arm","rate","file"])[values].mean().groupby(level=["arm","rate"]).mean().assign(region=k)
             for k,z in (("full",energy),("first",energy[energy.lead.eq(1)]),
                         ("early5",energy[energy.lead.le(5)]),("late5",energy[energy.lead.ge(16)]))]
    out=ROOT/"boundary_scores_42"
    out.mkdir(exist_ok=True)
    stats.to_csv(out/"paired.csv",index=False)
    file.to_csv(out/"file_scores.csv",index=False)
    file.groupby(["scope","rate","arm","checkpoint"])[list(METRICS)].mean().to_csv(out/"physical_mse.csv")
    pd.concat(summary).to_csv(out/"direction_summary.csv")
    NAMES.update(anchored="Observation-anchored oscillator",offset="Trainable offset envelope",anchored_damp="Anchored damping",
                 anchored_motion="Anchored motion control",anchored_fixed="Fixed anchored oscillator",fixed_dynamic="Fixed oscillator",
                 oscillator="Learned oscillator without endpoint constraint")
    curves(frame,out,STEPS[-1],{*ARMS,*REFERENCES[:6]})
    assert all(Image.open(p).size==(1500,600) for p in out.glob("*.png"))
    save_receipt(out,"receipt.json",code=sha_file(Path(__file__)),fit=sha_file(trained/"receipt.json"),
                 basic=sha_file(basic/"receipt.json"),references=[sha_file(p/"receipt.json") for p in identity],
                 new_native_denoises=0,independent_confirmation_opened=0)
    check=stats.arm.isin(("anchored",FIXED,"offset"))&stats.reference.isin((ANCHOR_LABEL,EMPIRICAL,FIXED,"oscillator",*ARMS))
    print(stats[check].query("rate==0 and checkpoint==480 and view=='full' and metric in ['mse','first','late5']")
          [["arm","reference","metric","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
