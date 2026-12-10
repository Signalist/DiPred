"""Report true point error alongside local action classification."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_episode import FITS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES,curves
from score_episode import REFS,old
from score_match import ROOT
from score_medium import phases
from score_window import assert_common

NAMES.update(action_anchor="Same frozen point",action_sign="Supervised signed action",action_point="Point loss only",
             action_shuffled="Shuffled sign auxiliary",ridge_signed="Observed support ridge")


def run(role):
    dest=ROOT/"score"/f"action_{role}_42"
    roots=(ROOT/"action"/f"{role}_42",ROOT/"fits"/f"{role}_42",ROOT/"signed"/f"{role}_42",FITS/f"{role}_prefix_42_480")
    activity,match,signed,episode=[checked(p,"physical_leads.csv.gz") for p in roots]
    index=["scope","file","rate","boundary","lead","seed","checkpoint"]
    def base(v,arm):
        return v[v.arm.eq(arm)].set_index(index).mse.sort_index()
    for arr,name in ((match,"match_anchor"),(signed,"signed_anchor"),(episode,"episode_anchor")):
        pd.testing.assert_series_equal(base(activity,"action_anchor"),base(arr,name),rtol=1e-7,atol=1e-12)
    refs,source=old()
    table=pd.concat((activity,match,signed,episode,refs),ignore_index=True)
    assert_common(table)
    main=["action_sign","action_point","action_shuffled"]
    other=["action_anchor","patch_match","signed_patch","direct_moment","ridge_signed",*REFS]
    pairs=[(a,b) for a in main for b in (*main,*other) if b in set(table.arm) and a!=b]
    score=fit_scores(table,pairs,[240,480])
    dest.mkdir(exist_ok=True,parents=True)
    score.to_csv(dest/"paired.csv",index=False)
    phases(table).to_csv(dest/"file_scores.csv",index=False)
    curves(table,dest,480,set(main)|{"action_anchor","native","simple_refit","strong_fixed","patch_match"})
    verify=checked(roots[0],"action_scores.csv")
    keys=["scope","rate","arm","checkpoint"]
    vals=["sign_accuracy","weighted_accuracy","action_energy","free_energy","action_twice_alignment"]
    verify.groupby(keys+["file"])[vals].mean().groupby(level=keys).mean().to_csv(dest/"action_metrics.csv")
    save_receipt(dest,"receipt.json",code=sha_file(__file__),same_frozen_anchor=True,
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*roots,*source)},
                 new_native_denoises=0,new_confirmation_opened=0)
    print(score.query("checkpoint==480 and rate==0 and metric=='mse' and view=='full' and arm=='action_sign'")
         [["scope","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("mixed","measured"),default="mixed")
    args=cli.parse_args()
    run(args.role)
