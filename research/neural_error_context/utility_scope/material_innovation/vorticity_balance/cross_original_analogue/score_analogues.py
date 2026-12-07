"""Compare verified source-error actions with fixed physical strong baselines."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from diagnose_analogues import ROOT
from fit_episode import FITS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_episode import REFS, old
from score_medium import METRICS, phases
from score_stage_directions import anchors
from score_window import assert_common

NAMES.update(analogue_anchor="Frozen strong point",raw_native="Native analogues",
             equal_native="Native, equal action energy",equal_history="History, equal action energy",
             equal_shifted="Shifted Native",equal_past="Closest past",equal_activity="Local motion control",
             offline_shell_oracle="Offline direction selection",cross_equal_native="Cross-medium donors")


def score(role):
    root=ROOT/"diagnostic"/role
    direct=FITS/f"{role}_prefix_42_480"
    raw=checked(root,"physical_leads.csv.gz")
    old_direct=checked(direct,"physical_leads.csv.gz")
    pd.testing.assert_series_equal(anchors(raw,"analogue_anchor"),anchors(old_direct,"episode_anchor"),
                                   atol=1e-12,rtol=1e-7)
    older,proofs=old()
    all_scores=pd.concat([raw,older],ignore_index=True)
    assert_common(all_scores)
    options=[("equal_native",k) for k in ("equal_history","equal_shifted","equal_activity","equal_past","analogue_anchor")]
    options += [("raw_native",k) for k in ("raw_history","raw_shifted","raw_activity","raw_past","analogue_anchor",*REFS)]
    options += [(k,"analogue_anchor") for k in ("equal_history","equal_activity","offline_shell_oracle","raw_history")]
    if role=="mixed":
        options += [("equal_native","cross_equal_native"),("equal_history","cross_equal_history"),
                    ("offline_shell_oracle","cross_offline_shell_oracle")]
    table=fit_scores(all_scores,options,[0])
    out=ROOT/"score"/role
    out.mkdir(exist_ok=True,parents=True)
    table.to_csv(out/"paired.csv",index=False)
    files=phases(all_scores)
    files.to_csv(out/"file_scores.csv",index=False)
    files.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute.csv")
    frames={"native","simple_refit","analogue_anchor","raw_native","equal_native","equal_history",
            "equal_past","equal_shifted","equal_activity","offline_shell_oracle","cross_equal_native"}
    curves(all_scores,out,0,frames&set(raw.arm)|{"native","simple_refit"})
    info=checked(root,"matching_windows.csv.gz")
    dims=["scope","arm","role","rate"]
    info.groupby(dims+["file"])[["history_distance","coherence"]].mean().groupby(level=dims).mean().to_csv(out/"matching.csv")
    work=checked(root,"signed_windows.csv.gz")
    cols=["base","mse","twice_alignment","energy"]
    z=work.groupby(["scope","rate","arm","file"])[cols].mean().groupby(level=[0,1,2]).mean()
    z.assign(gain_pct=100*(1-z.mse/z.base)).to_csv(out/"utility.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),inputs={
        str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (root,direct,*proofs)},
        new_native_denoises=0,new_confirmation_opened=0)
    print(table.query("scope=='measured_original' and view=='full' and metric=='mse' and rate==0")
          [["arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=("measured","mixed"))
    a=cli.parse_args()
    score(a.role)
