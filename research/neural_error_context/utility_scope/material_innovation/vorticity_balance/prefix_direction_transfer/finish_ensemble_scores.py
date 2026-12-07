"""Finish rendering and per-seed physical risk tables from the completed pooled score."""
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_nested_ensemble import OUT, ROOT
from score_components import checked
from score_direction_readout import curves, frozen_refs
from score_medium import METRICS, phases
from score_nested_ensemble import NAMES
from score_window import assert_common


def run():
    files = [OUT/f"{s}_480" for s in (42,7,109)]
    previous,refs = frozen_refs()
    data = pd.concat([*(checked(p,"physical_leads.csv.gz") for p in files),previous],ignore_index=True)
    assert_common(data)
    out = ROOT/"score/ensemble_42_7_109_480"
    paired = pd.read_csv(out/"paired.csv")
    assert set(paired.checkpoint)=={240,480} and paired.scope.nunique()==5
    scores = phases(data)
    scores.to_csv(out/"file_scores.csv",index=False)
    scores.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    by_seed = data.groupby(["scope","arm","checkpoint","rate","seed","file"])[list(METRICS)].mean()
    by_seed.groupby(level=[0,1,2,3,4]).mean().to_csv(out/"seed_absolute_scores.csv")
    curves(data,out,480,set(data.arm))
    save_receipt(out,"receipt.json",frozen_score_code=sha_file(Path(__file__).with_name("score_nested_ensemble.py")),
                 completion_code=sha_file(__file__),inputs={
                     str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*files,*refs)},
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
