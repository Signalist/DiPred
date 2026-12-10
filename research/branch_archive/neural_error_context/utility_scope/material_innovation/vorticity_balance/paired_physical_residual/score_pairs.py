"""Report original-file paired forecasts, complete curves and matched anchors."""
import argparse
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_episode import FITS
from fit_horizon_state import save_receipt, verify
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES
from score_episode import score
from score_window import assert_common

ROOT = Path(__file__).resolve().parent
NAMES.update(paired_anchor="Same frozen anchor", paired_independent="Independent physical MSE",
             paired_aligned="Aligned error covariance loss", paired_spatial_shift="Shifted covariance loss",
             factor_anchor="Same frozen anchor", canonical_signed="Canonical signed state",
             canonical_mismatch="Canonical mismatched support", flexible_signed="Native-dependent state",
             canonical_without_explicit_native="Canonical state without explicit Native")


def main(family, role, seeds):
    fit = "fits" if family == "paired" else "factor"
    roots = [ROOT/fit/f"{role}_{s}" for s in seeds]
    controls = [FITS/f"{role}_prefix_{s}_480" for s in seeds]
    primary = "paired_aligned" if family == "paired" else "canonical_signed"
    anchor = "paired_anchor" if family == "paired" else "factor_anchor"
    dest = ROOT/"score"/(f"{family}_{role}_"+"_".join(map(str,seeds)))
    if (dest/"receipt.json").exists():
        identity = verify(dest)
        assert all(identity["inputs"][str(p.relative_to(ROOT.parent))]==sha_file(p/"receipt.json") for p in roots)
    else:
        score(roots,dest,primary,anchor,[240,480],True)
    current = pd.concat([checked(p,"physical_leads.csv.gz") for p in roots],ignore_index=True)
    previous = pd.concat([checked(p,"physical_leads.csv.gz") for p in controls],ignore_index=True)
    key = ["scope","file","rate","boundary","lead","seed","checkpoint"]
    def path(table, arm):
        return table[table.arm.eq(arm)].set_index(key).mse.sort_index()
    pd.testing.assert_series_equal(path(current,anchor),path(previous,"episode_anchor"),rtol=1e-7,atol=1e-12)
    difference = None
    aggregate_difference = None
    if family=="paired":
        a,b = path(current,"paired_independent"),path(previous,"direct_moment")
        value = a-b
        difference = float(value.abs().max())
        group = ["scope","checkpoint","rate"]
        equal_files = ["scope","checkpoint","rate","seed","file"]
        local = a.groupby(level=equal_files).mean().groupby(level=group).mean()
        archived = b.groupby(level=equal_files).mean().groupby(level=group).mean()
        aggregate_difference = float((100*(local-archived)/archived).abs().max())
        assert aggregate_difference<.05,aggregate_difference
    raw = pd.concat([current,previous],ignore_index=True)
    assert_common(raw)
    pairs = [(primary,x) for x in ("ridge_signed","direct_moment","ridge_mispaired")]
    fit_scores(raw,pairs,[240,480]).to_csv(dest/"published_matched_direct.csv",index=False)
    save_receipt(dest,"comparison_receipt.json",code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*roots,*controls)},
                 score=sha_file(dest/"receipt.json"),identical_anchor=True,independent_baseline_max_mse_delta=difference,
                 independent_baseline_max_scope_rate_delta_pct=aggregate_difference,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family",choices=("paired","factor"))
    parser.add_argument("role",choices=("mixed","measured"))
    parser.add_argument("--seeds",type=int,nargs="+",default=[42])
    args=parser.parse_args()
    main(args.family,args.role,args.seeds)
