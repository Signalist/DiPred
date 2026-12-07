"""Score direct spatial-remainder replicates and distinguish explicit Native input effects."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_band_state import STEPS
from fit_complement_native import VARIANTS
from fit_horizon_state import save_receipt
from fit_medium_transfer import ROOT as PREVIOUS
from physical_scores import fit_scores
from score_components import checked

ROOT = Path(__file__).resolve().parent
CURRENT = ROOT/"frequency_complement"
DESIGN = "mixed_high_history"
SEEDS = (42,7,109)
FIXED = ("native","simple_refit","seed_only","strong_fixed","joint_ref_mixed","joint_ref_measured")
REFERENCES = ("published_combination","published_strict_history","ordinary_ridge","published_fforma6","empirical_replayed")
COMPETITION = ("mixed_immediate_query","mixed_recurrent_seed","measured_recurrent_seed")


def averaged():
    prev = PREVIOUS/"score/medium_42_7_109"
    controls = PREVIOUS/"controls/42"
    archived = ROOT/"archived_references"
    seeds = [CURRENT/str(s) for s in SEEDS]
    arms = [checked(p,"physical_leads.csv.gz").query("arm==@DESIGN") for p in seeds]
    for seed,r in zip(SEEDS,arms):
        assert set(r.seed)=={seed}
    c = [checked(p,"physical_leads.csv.gz") for p in (prev,controls,archived)]
    baseline = pd.concat((c[0].query("arm in @FIXED or arm in @COMPETITION"),
                         c[1].query("arm=='mixed_immediate_query'"),c[2].query("arm in @REFERENCES")),ignore_index=True)
    q = pd.concat((*arms,baseline),ignore_index=True)
    pairs = [(DESIGN,a) for a in (*FIXED,*REFERENCES,*COMPETITION)]
    out = CURRENT/"repeat_score"
    out.mkdir(exist_ok=True)
    fit_scores(q,pairs,STEPS).to_csv(out/"paired.csv",index=False)
    checks = []
    for seed,new in zip(SEEDS,arms):
        keep = baseline[(baseline.seed.isin((0,seed))) | (~baseline.arm.isin(
            ("mixed_recurrent_seed","measured_recurrent_seed")))]
        checks.append(fit_scores(pd.concat((new,keep),ignore_index=True),pairs,STEPS).assign(seed=seed))
    pd.concat(checks,ignore_index=True).to_csv(out/"seed_paired.csv",index=False)
    figures = {}
    specs = {
        "native":"Native DiPred","simple_refit":"SimpleRes","strong_fixed":"Frozen strong direct",
        "joint_ref_mixed":"Matched joint source","measured_recurrent_seed":"Measured recurrent",
        "published_combination":"Published learned combination","empirical_replayed":"Inverse-error combination",
        DESIGN:"Neural fine-grid remainder",
    }
    active = q[q.checkpoint.isin((0,960)) & q.arm.isin(specs)]
    for (scope,rate),v in active.groupby(["scope","rate"]):
        levels = v.groupby(["arm","file","lead","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
        points = levels.groupby(level=["arm","lead"]).mean().unstack("arm")
        render(points,specs,out/f"{scope}_{rate}")
        figures[(scope,rate)] = points
    images = sorted(out.glob("*.png"))
    assert len(images)==4*q.scope.nunique() and all(Image.open(p).size==(1500,600) for p in images)
    pd.concat([p.reset_index().assign(scope=k[0],rate=k[1]) for k,p in figures.items()]).to_csv(out/"curves.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*seeds,prev,controls,archived)},
                 seeds=list(SEEDS),new_denoises=0,new_confirmation_opened=0)


def variants():
    out = CURRENT/"native_score"
    out.mkdir(exist_ok=True)
    anchor = CURRENT/"42"
    diagnostic = CURRENT/"native_diagnostic"
    a = checked(anchor,"physical_leads.csv.gz").query("arm==@DESIGN")
    b = checked(diagnostic,"physical_leads.csv.gz")
    assert set(b.arm)==set(VARIANTS)
    data = pd.concat((a,b),ignore_index=True)
    pairs = [(DESIGN,v) for v in VARIANTS] + [(v,VARIANTS[0]) for v in VARIANTS[1:]]
    fit_scores(data,pairs,STEPS).to_csv(out/"paired.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),anchor=sha_file(anchor/"receipt.json"),
                 variants=sha_file(diagnostic/"receipt.json"),native_still_required_in_fixed_anchor=True,
                 new_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("replicates","native"))
    a=parser.parse_args()
    (averaged if a.mode=="replicates" else variants)()
