"""Verify opposite mean-field behavior against ridge on all already used PIV panels."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file, write
from fit_measured_scope import OUT as FROZEN, SEEDS
from physical_scores import fit_scores
from replicate_activity import OUT as MODELS
from score_components import checked

ROOT = Path(__file__).resolve().parent
EXTERNAL = ROOT/"activity_poitiers_replicated"
OUT = ROOT/"facility_contrast"
METRICS = ("mse","mean_field","dynamic","lag1","lag4","first","early5","late5")


def run():
    fits = [MODELS/str(s) for s in SEEDS]
    baselines = [FROZEN/str(s) for s in SEEDS]
    drawn = [checked(p,"physical_leads.csv.gz").query("arm in ['scale_signed', 'ordinary_ridge']")
             for p in (*fits,*baselines)]
    scores = fit_scores(pd.concat(drawn,ignore_index=True),[("scale_signed","ordinary_ridge")],(480,))
    shown = scores.query("view=='full' & rate==0").copy()
    shown = shown[shown.metric.isin(METRICS)]
    external = checked(EXTERNAL,"paired.csv").query("seed=='all' & reference=='ordinary_ridge'")
    columns = ["scope","metric","effect_pct","file_lo","file_hi","candidate_mse","reference_mse","files"]
    total = pd.concat((shown[columns], external.assign(scope="poitiers_previously_used")[columns]),ignore_index=True)
    OUT.mkdir(exist_ok=True)
    table = OUT/"paired.csv"
    total.to_csv(table,index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),external=sha_file(EXTERNAL/"receipt.json"),
          source={p.name:sha_file(p/"receipt.json") for p in fits},
          ordinary_ridge={p.name:sha_file(p/"receipt.json") for p in baselines},
          new_native_denoises=0,new_confirmation_opened=0,products={table.name:sha_file(table)}))
    print(total[total.metric.isin(("mse","mean_field","dynamic"))].round(5).to_string(index=False))


if __name__=="__main__":
    run()
