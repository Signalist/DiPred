"""Score physical point predictions with matched pair-state controls."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_episode import FITS
from fit_horizon_state import save_receipt
from fit_pair_state import MODES, ROOT, STEPS
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_episode import REFS, old
from score_medium import METRICS, phases
from score_stage_directions import anchors
from score_window import assert_common

NAMES.update(pair_aligned="True cross-original supervision",pair_mse="Matched point MSE",
             pair_wrong="Mismatched pair direction",pair_history_query="Explicit Native removed",
             pair_motion="Matched observed motion",analogue_anchor="Frozen strong forecast",
             prior_signed_480="Published signed packing (480)",direct_moment_480="Direct learned response (480)",
             history_donor="Legal history donor diagnostic",history_two_scales="Diagnostic: mean and motion",
             pair_no_context="History query with observed motion")


def score(role,seeds):
    parts=[ROOT/"fits"/f"{role}_{seed}" for seed in seeds]
    direct=[FITS/f"{role}_prefix_{seed}_480" for seed in seeds]
    orig=[ROOT.parent/"local_native_correspondence"/"signed"/f"{role}_{seed}" for seed in seeds]
    block=pd.concat([checked(p,"physical_leads.csv.gz") for p in parts],ignore_index=True)
    ref=pd.concat([checked(p,"physical_leads.csv.gz") for p in direct],ignore_index=True)
    pd.testing.assert_series_equal(anchors(block,"analogue_anchor"),anchors(ref,"episode_anchor"),
                                   atol=1e-12,rtol=1e-7)
    trained=ref.query("arm=='direct_moment' and checkpoint==480").assign(arm="direct_moment_480",checkpoint=0)
    prev=pd.concat([checked(p,"physical_leads.csv.gz").query("arm=='signed_patch' and checkpoint==480")
                    for p in orig],ignore_index=True).assign(arm="prior_signed_480",checkpoint=0)
    plus,ids=old()
    analogue=ROOT/"diagnostic"/role
    bonus=checked(analogue,"physical_leads.csv.gz").query("arm=='raw_history'").assign(arm="history_donor")
    components=ROOT/"components"
    if role=="measured":
        bonus=pd.concat((bonus,checked(components,"physical_leads.csv.gz").query("arm=='history_two_scales'")),
                        ignore_index=True)
        ids.append(components)
    score_data=pd.concat([block,trained,prev,bonus,plus],ignore_index=True)
    assert_common(score_data)
    joined=tuple(k for k in ("history_donor","history_two_scales") if k in set(score_data.arm))
    comparisons=[("pair_aligned",b) for b in
                 (*MODES[1:],"analogue_anchor","prior_signed_480","direct_moment_480",*joined,*REFS)]
    comparisons += [("pair_mse",b) for b in ("analogue_anchor","prior_signed_480",*joined)]
    table=fit_scores(score_data,comparisons,list(STEPS))
    out=ROOT/"score"/(f"pair_{role}_"+"_".join(map(str,seeds)))
    out.mkdir(exist_ok=True,parents=True)
    table.to_csv(out/"paired.csv",index=False)
    files=phases(score_data)
    files.to_csv(out/"file_scores.csv",index=False)
    files.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute.csv")
    terms=pd.concat([checked(p,"signed_utility.csv.gz") for p in parts],ignore_index=True)
    k=["scope","arm","region","checkpoint","rate"]
    col=["reference_mse","twice_alignment","energy","updated_mse"]
    terms.groupby(k+["file"])[col].mean().groupby(level=k).mean().to_csv(out/"signed_utility.csv")
    curves(score_data,out,STEPS[-1],{*MODES,"analogue_anchor","prior_signed_480","direct_moment_480",
                                     "native","simple_refit","history_donor"})
    if len(seeds)>1:
        for seed in seeds:
            raw=score_data[score_data.seed.isin((0,seed))]
            fit_scores(raw,comparisons,list(STEPS)).to_csv(out/f"seed_{seed}.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),inputs={
        str(i.relative_to(ROOT.parent)):sha_file(i/"receipt.json") for i in (*parts,*orig,*direct,analogue,*ids)},
        new_native_denoises=0,new_confirmation_opened=0)
    print(table.query("scope=='measured_original' and arm=='pair_aligned' and view=='full' and rate==0 and metric=='mse'")
          [["checkpoint","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument("--role",choices=("measured","mixed"),default="measured")
    c.add_argument("--seeds",nargs="+",type=int,default=[42])
    a=c.parse_args()
    score(a.role,a.seeds)
