"""Use complete physical traces and equal-original scores for the matched band study."""

from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from band_state import ARMS
from fit_band_state import STEPS
from fit_horizon_state import save_receipt
from fit_medium_transfer import ROOT as PREVIOUS
from physical_scores import fit_scores
from score_components import checked
from score_medium import METRICS, phases, within_stratum

ROOT = Path(__file__).resolve().parent
NAMES = {
    "native":"Native DiPred",
    "simple_refit":"SimpleRes",
    "strong_fixed":"Frozen strong direct",
    "joint_ref_mixed":"Matched source joint",
    "mixed_recurrent_seed":"Previous joint recurrent",
    "mixed_immediate_query":"Previous immediate",
    "band_ordered":"Ordered common-band pairs",
    "band_mismatched":"Mismatched pairs",
    "band_motion":"Matched-energy motion",
    "full_ordered":"Whole-band pairs",
}
OLD = (*list(NAMES)[:6], "seed_only", "joint_ref_measured", "mixed_parallel_seed", "mixed_recurrent_motion")
KEY = ["scope","fold","file","rate","boundary","lead"]
REFERENCES = PREVIOUS/"score/42", PREVIOUS/"controls/42"
PAIRS = [(a,b) for a in ARMS for b in OLD[:8]]
PAIRS.extend(("band_ordered",b) for b in (*ARMS[1:],"band_ordered_erased",*OLD[8:]))


def books(new):
    issued = [checked(p,"physical_leads.csv.gz") for p in REFERENCES]
    old = pd.concat(issued, ignore_index=True).query("arm in @OLD")
    assert not old.duplicated(KEY+["arm","checkpoint"]).any()
    key = ["scope","fold","file","rate","boundary","lead"]
    one = new.query("arm=='band_ordered' and checkpoint==960")
    for arm, panel in old.groupby("arm"):
        existing = panel[key].drop_duplicates()
        matches = one.merge(existing,on=key,validate="one_to_one")
        assert len(matches)==len(existing)==len(one),(arm,len(matches),len(one))
    return pd.concat((new,old),ignore_index=True)


def curves(data, out):
    rows = []
    p = data[data.arm.isin(NAMES) & data.checkpoint.isin((0,960))]
    for (scope,rate), group in p.groupby(["scope","rate"]):
        lead = group.groupby(["file","arm","lead"]).mse.mean()
        curve = lead.groupby(level=["arm","lead"]).mean().unstack("arm")
        render(curve,NAMES,out/f"{scope}_{rate}")
        rows.append(curve.reset_index().assign(scope=scope,rate=rate))
    pictures = sorted(out.glob("*.png"))
    assert len(pictures)==4*data.scope.nunique() and all(Image.open(p).size==(1500,600) for p in pictures)
    pd.concat(rows,ignore_index=True).to_csv(out/"curves.csv",index=False)


def run():
    source = ROOT/"fits/42"
    out = ROOT/"score"
    out.mkdir(parents=True,exist_ok=True)
    raw = books(checked(source,"physical_leads.csv.gz"))
    scores = fit_scores(raw,PAIRS,STEPS)
    scores.to_csv(out/"paired.csv",index=False)
    originals = phases(raw)
    originals.to_csv(out/"original_scores.csv",index=False)
    keys = ["scope","rate","arm","checkpoint"]
    originals.groupby(keys,as_index=False)[list(METRICS)].mean().to_csv(out/"absolute_scores.csv",index=False)
    within_stratum(raw,PAIRS).to_csv(out/"interval_paired.csv",index=False)
    curves(raw,out)
    save_receipt(out,"receipt.json",fit=sha_file(source/"receipt.json"),scorer=sha_file(__file__),
                 references={p.parent.name:sha_file(p/"receipt.json") for p in REFERENCES},
                 new_denoises=0,new_confirmation_opened=0)
    keep = ["scope","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    print(scores.query("arm=='band_ordered' and checkpoint==960 and rate==0 and view=='full' and metric=='mse'")[keep]
          .round(4).to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
