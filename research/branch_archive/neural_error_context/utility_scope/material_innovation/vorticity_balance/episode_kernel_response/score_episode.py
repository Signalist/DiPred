"""Pair episode predictions and observed-suffix controls with actual archive references."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_episode import FITS,ROOT,ROLES,STEPS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES,curves,frozen_refs
from score_medium import METRICS,phases
from score_window import assert_common,joint_references

NAMES.update(episode_anchor="Same frozen anchor",ridge_signed="End-to-end signed solve",
             ridge_absolute="Absolute support",ridge_mispaired="Mismatched support",ridge_detached="Detached support fit",
             direct_moment="Direct learned moment",ridge_without_explicit_native="Explicit Native removed",
             horizon_anchor="Same frozen anchor",rolling_ridge="Rolling observed episodes",
             rolling_moment="Rolling support moment",long_ridge="Long observed episode",long_moment="Long support moment",
             long_energy_matched="Long direction, matched magnitude",previous_row_transport="Previous row transport")
REFS=("native","simple_refit","strong_fixed","complement_native","measured_hidden_reference","measured_clock_reference",
      "published_combination","published_strict_history","published_fforma6","ordinary_ridge","empirical_replayed",
      "previous_row_transport")


def old():
    previous,source=frozen_refs()
    ar,roots=joint_references()
    p=ar[ar.arm.isin(("published_strict_history","published_fforma6"))]
    # Old patch readout was selected before this phase; fold and lead identities match.
    former=[ROOT.parent/"output_null_transport"/f"transport/{s}_480" for s in (42,7,109)]
    q=pd.concat([checked(d,"physical_leads.csv.gz").query("checkpoint==480 and arm=='row_transport'")
                 for d in former],ignore_index=True)
    previous_row=q.assign(arm="previous_row_transport",checkpoint=0)
    return pd.concat((previous,p,previous_row),ignore_index=True),[*source,*roots,*former]


def score(folders,where,primary,anchor,steps,full):
    raw=[checked(q,"physical_leads.csv.gz") for q in folders]
    ref,proof=old()
    current=set(raw[0].arm)
    data=pd.concat((*raw,ref),ignore_index=True)
    active=set(data.arm)
    assert_common(data)
    latest=steps[-1]
    pairs=[(primary,k) for k in (*sorted(current),*REFS) if k!=primary and k in active]
    if full:
        pairs.extend((a,k) for a in sorted(current-{primary,anchor}) for k in (anchor,*REFS) if k!=a and k in active)
    report=fit_scores(data,sorted(set(pairs)),steps)
    where.mkdir(exist_ok=True,parents=True)
    report.to_csv(where/"paired.csv",index=False)
    table=phases(data)
    table.to_csv(where/"file_scores.csv",index=False)
    key=["scope","arm","checkpoint","rate"]
    data.groupby(key+["seed","file"])[list(METRICS)].mean().groupby(level=[0,1,2,3,4]).mean().to_csv(where/"seed_absolute.csv")
    terms=pd.concat([checked(q,"signed_utility.csv.gz") for q in folders],ignore_index=True)
    dims=["scope","arm","region","checkpoint","rate"]
    vals=["reference_mse","twice_alignment","energy","updated_mse"]
    terms.groupby(dims+["file"])[vals].mean().groupby(level=dims).mean().to_csv(where/"signed_utility.csv")
    support=pd.concat([checked(q,"observed_leaveout.csv.gz") for q in folders],ignore_index=True)
    dims=["scope","arm","rate","lead"]
    summary=support.groupby(dims+["file"])[["adapted_mse","base_mse"]].mean().groupby(level=dims).mean()
    summary.assign(observed_skill=100*(1-summary.adapted_mse/summary.base_mse)).to_csv(where/"short_leaveout.csv")
    labels=current|{"native","simple_refit","strong_fixed","measured_clock_reference"}
    curves(data,where,latest,labels)
    save_receipt(where,"receipt.json",code=sha_file(__file__),inputs={
        str(q.relative_to(ROOT.parent)):sha_file(q/"receipt.json") for q in (*folders,*proof)},
        new_native_denoises=0,new_confirmation_opened=0)
    print(report.query("arm==@primary and view=='full' and rate==0 and metric=='mse' and checkpoint==@latest")
          [["scope","reference","effect_pct","file_lo","file_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family",choices=("episode","horizon"),default="episode")
    cli.add_argument("--role",choices=ROLES,default="mixed")
    cli.add_argument("--proxy",choices=("warp","prefix"),default="prefix")
    cli.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    cli.add_argument("--steps",type=int,choices=STEPS,default=480)
    cli.add_argument("--full",action="store_true")
    a=cli.parse_args()
    if a.family=="episode":
        where=ROOT/"score"/(f"{a.role}_{a.proxy}_"+"_".join(map(str,a.seeds))+f"_{a.steps}")
        locations=[FITS/f"{a.role}_{a.proxy}_{s}_{a.steps}" for s in a.seeds]
        score(locations,where,"ridge_signed","episode_anchor",[k for k in STEPS if k<=a.steps],a.full)
    else:
        score([ROOT/"horizon_fit"/f"{a.role}_42"],ROOT/"score"/f"horizon_{a.role}_42",
              "long_ridge","horizon_anchor",[240,480],a.full)
