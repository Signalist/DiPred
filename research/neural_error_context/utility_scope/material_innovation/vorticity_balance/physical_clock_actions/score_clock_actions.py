"""Compare time and magnitude treatments under the same physical forecast evaluation."""

import argparse
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from clock_model import ARMS as TIME
from fit_clock import CONDITIONED, ROOT, SHELF
from fit_gain import OUTPUT
from fit_horizon_state import save_receipt
from gain_model import ARMS as GAIN
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_direction_readout import NAMES, curves
from score_medium import METRICS, phases
from score_window import assert_common

NAMES.update(intrinsic_clock="Observed characteristic times",labels_only_clock="Characteristic lead labels",
             mispaired_clock="Mispaired characteristic times",expert_aligned="Previously issued experts",
             issued="Previously issued correction",aligned_gain="Signed-alignment gain",
             motion_gain="Observed-motion gain",clock_gain="Clock and energy gain",
             frozen_scalar="Source scalar gain",frozen_lead_gain="Source lead gains",
             frozen="Frozen inverse MSE")


def run(kind,seeds):
    parent = SHELF if kind=="clock" else OUTPUT
    current = [parent/str(s) for s in seeds]
    values = [checked(path,"physical_leads.csv.gz") for path in current]
    expert = CONDITIONED/"expert_fits"/"42"
    fixed = checked(expert,"physical_leads.csv.gz")
    prior,_,_,references = fit_table()
    baseline = ("native","simple_refit","native_neural","history_neural","source_lead_blend","published_fforma6")
    baseline_points = prior[prior.arm.isin(baseline)]
    structure = TIME if kind=="clock" else GAIN
    if kind=="clock":
        baseline_points = pd.concat((fixed[fixed.arm.eq("expert_aligned")],baseline_points),ignore_index=True)
    for frame in values:
        anchor_parity(frame,fixed,"frozen","frozen")
        if kind=="gain":
            anchor_parity(frame,fixed[fixed.checkpoint.eq(480)],"issued","expert_aligned")
    frame = pd.concat((*values,baseline_points),ignore_index=True)
    assert_common(frame)
    candidate = structure[0]
    arms = (*structure,"frozen_scalar","frozen_lead_gain","issued") if kind=="gain" else structure
    tests = [(m,"frozen") for m in arms]
    names = set(frame.arm)
    tests += [(candidate,b) for b in (*baseline,*arms[1:],"expert_aligned") if b in names]
    out = ROOT/f"score_{kind}_{'_'.join(map(str,seeds))}"
    out.mkdir(exist_ok=True)
    scores = fit_scores(frame,tests,[240,480])
    scores.to_csv(out/"paired.csv",index=False)
    per_file = phases(frame)
    per_file.to_csv(out/"file_scores.csv",index=False)
    per_file.groupby(["scope","arm","rate","checkpoint"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    if len(seeds)>1:
        for seed,value in zip(seeds,values):
            comparison = pd.concat((value,baseline_points),ignore_index=True)
            fit_scores(comparison,tests,[480]).to_csv(out/f"seed_{seed}.csv",index=False)
    utility = pd.concat([checked(path,"signed_utility.csv.gz") for path in current],ignore_index=True)
    cols = ["scope","rate","arm","region"]
    utility.groupby([*cols,"file"])[["reference_mse","twice_alignment","energy","updated_mse"]].mean().groupby(
        level=[0,1,2,3]).mean().to_csv(out/"signed_utility.csv")
    curves(frame,out,480,{"native","frozen","expert_aligned",*arms} & names)
    save_receipt(out,"receipt.json",code=sha_file(Path(__file__)),
                 sources={str(f.relative_to(ROOT.parent)):sha_file(f/"receipt.json")
                          for f in (*current,expert,*references)},
                 new_native_denoises=0,new_confirmation_opened=0)
    display = scores.query("checkpoint==480 and rate==0 and view=='full' and metric=='mse'")
    print(display[["scope","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind",choices=("clock","gain"))
    cli.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    a = cli.parse_args()
    run(a.kind,a.seeds)
