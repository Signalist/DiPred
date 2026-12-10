"""Score local correspondence, controls and signed utility on held originals."""
import argparse
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_episode import FITS
from fit_horizon_state import save_receipt,verify
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES,curves
from score_episode import old,score
from score_medium import phases
from score_window import assert_common

ROOT=Path(__file__).resolve().parent
NAMES.update(match_anchor="Same frozen point",patch_match="Native patch match",patch_wrong_keys="Permuted patch keys",
             patch_additive="Additive patch match",patch_history_query="History match geometry",
             balanced_aligned="Bidirectional support assignment",balanced_displaced="Displaced support weights",
             balanced_wrong_keys="Bidirectional permuted keys",balance_anchor="Same frozen point",
             signed_anchor="Same frozen point",signed_patch="Two-sided signed response",
             signed_uniform="Position-centered response",signed_wrong_values="Matched-norm wrong direction",
             signed_absolute="Absolute observed error",
             direction_anchor="Same frozen point",fitted_motion="Observation and amplitude",
             fitted_geometry="Native match utility fit",fitted_wrong_sites="Shuffled-key utility fit",
             fitted_history_geometry="History match utility fit")


def arms(registry):
    items={
        "match":("fits","patch_match","match_anchor"),
        "balance":("balance","balanced_aligned","balance_anchor"),
        "signed":("signed","signed_patch","signed_anchor"),
    }
    folder,primary,anchor=items[registry]
    return folder,primary,anchor


def matched(registry,role,seeds):
    area,main,anchor=arms(registry)
    current=[ROOT/area/f"{role}_{n}" for n in seeds]
    direct=[FITS/f"{role}_prefix_{n}_480" for n in seeds]
    local=[ROOT/"fits"/f"{role}_{n}" for n in seeds]
    # Older matched retrieval was fitted for seed 42 only.
    prior=local if registry in ("balance","signed") and all((p/"receipt.json").is_file() for p in local) else []
    where=ROOT/"score"/(f"{registry}_{role}_"+"_".join(map(str,seeds)))
    if (where/"receipt.json").exists():
        measured=verify(where)
        assert all(measured["inputs"][str(q.relative_to(ROOT.parent))]==sha_file(q/"receipt.json") for q in current)
    else:
        score(current,where,main,anchor,[240,480],True)
    x,y=[pd.concat([checked(p,"physical_leads.csv.gz") for p in panels],ignore_index=True) for panels in (current,direct)]
    key=["scope","file","rate","boundary","lead","seed","checkpoint"]
    def value(panel,a):
        return panel[panel.arm.eq(a)].set_index(key).mse.sort_index()
    pd.testing.assert_series_equal(value(x,anchor),value(y,"episode_anchor"),rtol=1e-7,atol=1e-12)
    if prior:
        z=pd.concat([checked(p,"physical_leads.csv.gz") for p in prior],ignore_index=True)
        pd.testing.assert_series_equal(value(x,anchor),value(z,"match_anchor"),rtol=1e-7,atol=1e-12)
        x=pd.concat([x,z],ignore_index=True)
    merged=pd.concat([x,y],ignore_index=True)
    assert_common(merged)
    names=("ridge_signed","direct_moment","ridge_mispaired")
    if prior:
        names=(*names,"patch_match","patch_wrong_keys","patch_additive","patch_history_query")
    q=fit_scores(merged,[(main,k) for k in names],[240,480])
    q.to_csv(where/"matched_original.csv",index=False)
    save_receipt(where,"comparison_receipt.json",code=sha_file(__file__),same_frozen_anchor=True,
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*current,*direct,*prior)},
                 score=sha_file(where/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)
    print(q.query("checkpoint==480 and rate==0 and metric=='mse' and view=='full'")
           [["scope","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


def direction(role):
    folder=ROOT/"direction"/role
    out=ROOT/"score"/f"direction_{role}"
    original=checked(folder,"physical_leads.csv.gz")
    previous,refs=old()
    data=pd.concat((original,previous),ignore_index=True)
    assert_common(data)
    pairs=[(a,b) for a in ("oracle_true_direction","fitted_geometry") for b in sorted(set(data.arm))
           if b!=a and b!="oracle_true_direction"]
    score_table=fit_scores(data,pairs,[0])
    out.mkdir(exist_ok=True,parents=True)
    score_table.to_csv(out/"paired.csv",index=False)
    phases(data).to_csv(out/"file_scores.csv",index=False)
    curves(data,out,0,{"direction_anchor","native","simple_refit","strong_fixed","fitted_geometry",
                        "fitted_wrong_sites","fitted_motion","fitted_history_geometry"})
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (folder,*refs)},
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family",choices=("match","balance","signed","direction"))
    cli.add_argument("role",choices=("mixed","measured"))
    cli.add_argument("--seeds",type=int,nargs="+",default=[42])
    args=cli.parse_args()
    if args.family=="direction":
        direction(args.role)
    else:
        matched(args.family,args.role,args.seeds)
