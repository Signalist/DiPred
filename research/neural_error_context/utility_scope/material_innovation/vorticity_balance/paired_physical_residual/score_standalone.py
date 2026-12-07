"""Score isolated states with one common anchor and paired originals."""
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_episode import FITS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_episode import REFS, old
from score_medium import phases
from score_window import assert_common

ROOT=Path(__file__).resolve().parent
NAMES.update(isolated_anchor="Same frozen anchor",isolated_canonical_signed="Isolated canonical state",
             isolated_canonical_mismatch="Isolated mismatched state",isolated_flexible_signed="Isolated flexible state",
             mixed_isolated_signed="Mixed-source isolated canonical",direct_moment="Full direct reference")


def run():
    base, refs=old()
    previous=FITS/"mixed_prefix_42_480"
    prior=checked(previous,"physical_leads.csv.gz").query("arm in ('episode_anchor','direct_moment','ridge_signed')")
    for role in ("mixed","measured"):
        loc=ROOT/"isolated"/f"{role}_42"
        other=ROOT/"isolated"/"mixed_42"
        raw=checked(loc,"physical_leads.csv.gz")
        key=["scope","file","rate","boundary","lead"]
        current=raw[raw.arm.eq("isolated_anchor")].set_index(key).mse.sort_index()
        original=prior[prior.arm.eq("episode_anchor")].set_index(key).mse.sort_index()
        pd.testing.assert_series_equal(current,original,rtol=1e-7,atol=1e-12)
        data=[raw,base,prior[~prior.arm.eq("episode_anchor")]]
        uses=[loc,previous,*refs]
        if role=="measured":
            alternative=checked(other,"physical_leads.csv.gz").query("arm=='isolated_canonical_signed'")
            data.append(alternative.assign(arm="mixed_isolated_signed"))
            uses.append(other)
        table=pd.concat(data,ignore_index=True)
        assert_common(table)
        arms=set(table.arm)
        names=("isolated_anchor","isolated_canonical_mismatch","isolated_flexible_signed",
               "mixed_isolated_signed","direct_moment","ridge_signed",*REFS)
        pairs=[("isolated_canonical_signed",r) for r in names if r in arms]
        summary=fit_scores(table,pairs,[240,480])
        out=ROOT/"score"/f"isolated_{role}_42"
        out.mkdir(exist_ok=True,parents=True)
        summary.to_csv(out/"paired.csv",index=False)
        phases(table).to_csv(out/"file_scores.csv",index=False)
        labels={c for c in names if c.startswith(("isolated_","mixed_isolated"))}
        selected=labels|{"isolated_canonical_signed","native","simple_refit","direct_moment","strong_fixed"}
        curves(table,out,480,selected&arms)
        save_receipt(out,"receipt.json",code=sha_file(__file__),
                     inputs={str(q.relative_to(ROOT.parent)):sha_file(q/"receipt.json") for q in uses},
                     new_native_denoises=0,new_confirmation_opened=0)
        print(summary.query("view=='full' and rate==0 and metric=='mse' and checkpoint==480")
                     [["scope","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),
              flush=True)


if __name__=="__main__":
    run()
