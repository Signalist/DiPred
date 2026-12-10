"""Score the learned oscillator against matched controls and the fixed direction."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_dynamic_oscillator import ANCHOR_LABEL,ARMS,EMPIRICAL,OUT,ROOT,STEPS
from fit_horizon_state import save_receipt,verify
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_dictionary import NAMES,curves
from score_direction_panel import OUT as PREVIOUS
from score_medium import METRICS,phases
from score_supervised import later_only

REFERENCES=(ANCHOR_LABEL,EMPIRICAL,"native","simple_refit","native_neural","history_neural",
            "source_lead_blend","empirical_replayed")


def run(seed):
    trained=OUT/str(seed)
    fit=verify(trained)
    assert fit["updates"]==7200 and len(fit["products_by_fit"])==15
    raw=checked(trained,"physical_leads.csv.gz")
    prior=checked(PREVIOUS,"physical_leads.csv.gz")
    anchor_parity(raw,prior,ANCHOR_LABEL,ANCHOR_LABEL)
    keys=["fold","file","boundary","rate","arm","checkpoint"]
    assert not raw.duplicated([*keys,"lead"]).any()
    assert raw.groupby(keys).lead.nunique().eq(20).all()
    partial,_,_,parents=fit_table()
    others=partial[partial.scope.eq("measured_original") & partial.arm.isin(REFERENCES[4:])]
    full=pd.concat((raw,prior[prior.arm.isin(REFERENCES[2:4])],others),ignore_index=True)
    pairs=[(k,j) for k in ARMS for j in REFERENCES]
    pairs.extend(("oscillator",a) for a in ARMS[1:])
    pairs.append((EMPIRICAL,ANCHOR_LABEL))
    scored=pd.concat((fit_scores(full,pairs,STEPS),later_only(full,pairs)),ignore_index=True)
    summaries=phases(full)
    directions=checked(trained,"action_leads.csv.gz")
    cols=["reference_mse","twice_alignment","action_energy","corrected_mse"]
    np.testing.assert_allclose(directions.reference_mse-directions.twice_alignment+directions.action_energy,
                               directions.corrected_mse,rtol=3e-6,atol=2e-9)
    labels=(("full",directions),("first",directions[directions.lead.eq(1)]),
            ("early5",directions[directions.lead.le(5)]),("late5",directions[directions.lead.ge(16)]))
    portions=[g.groupby(["arm","rate","file"])[cols].mean().groupby(level=["arm","rate"]).mean().assign(region=k)
              for k,g in labels]
    dest=ROOT/f"dynamic_scores_{seed}"
    dest.mkdir(exist_ok=True)
    scored.to_csv(dest/"paired.csv",index=False)
    summaries.to_csv(dest/"file_scores.csv",index=False)
    pd.concat(portions).to_csv(dest/"direction_summary.csv")
    summaries.groupby(["scope","rate","arm","checkpoint"])[list(METRICS)].mean().to_csv(dest/"physical_mse.csv")
    NAMES.update(oscillator="Learned oscillator",constant="Constant-frequency control",reversed="Reversed history",
                 damped="Damping direction",motion_error="Norm-matched motion input",fixed_dynamic="Fixed oscillator direction")
    curves(full,dest,STEPS[-1],{*ARMS,*REFERENCES[:4]})
    assert all(Image.open(p).size==(1500,600) for p in dest.glob("*.png"))
    save_receipt(dest,"receipt.json",code=sha_file(Path(__file__)),fit=sha_file(trained/"receipt.json"),
                 earlier=sha_file(PREVIOUS/"receipt.json"),references=[sha_file(p/"receipt.json") for p in parents],
                 independent_confirmation_opened=0,new_native_denoises=0)
    picked=(scored.arm.isin(("oscillator",EMPIRICAL))|scored.reference.eq(ANCHOR_LABEL))&scored.reference.isin(
        (ANCHOR_LABEL,EMPIRICAL,*ARMS))
    print(scored[picked].query("rate==0 and view=='full' and metric=='mse'")
          [["checkpoint","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    run(cli.parse_args().seed)
