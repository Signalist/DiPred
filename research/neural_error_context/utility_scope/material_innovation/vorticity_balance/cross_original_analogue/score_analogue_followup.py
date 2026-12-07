"""Compare bias and learned-depth controls at matching physical resolution."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from diagnose_analogues import ROOT
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_episode import old
from score_medium import METRICS, phases
from score_window import assert_common

NAMES.update(analogue_anchor="Frozen strong point", global_mean="Source mean",history_anomaly="History anomaly",
             history_two_scales="Independent mean and dynamic scales",history_steady="Window mean action",
             history_dynamic="Dynamic history action", native_dynamic="Dynamic Native action",
             shifted_dynamic="Dynamic shifted Native",learned_history="Physical history coordinates",
             learned_native="Physical Native coordinates",learned_pair_aligned="Learned true pair coordinates",
             learned_pair_mse="Point-MSE coordinates",learned_pair_wrong="Learned mismatched coordinates",
             learned_pair_history_query="Learned history query coordinates")


def score(name):
    root=ROOT/name
    data=checked(root,"physical_leads.csv.gz")
    refs,ids=old()
    all_scores=pd.concat((data,refs),ignore_index=True)
    assert_common(all_scores)
    if name=="components":
        pairs=[(n,"analogue_anchor") for n in sorted(set(data.arm)-{"analogue_anchor"})]
        pairs.extend((("history_dynamic","native_dynamic"),("history_dynamic","shifted_dynamic"),
                      ("history_anomaly","native_anomaly"),("history_two_scales","analogue_history")))
    else:
        pairs=[(a,"analogue_anchor") for a in sorted(set(data.arm)-{"analogue_anchor"})]
        pairs.extend(("learned_pair_aligned",a) for a in sorted(set(data.arm)-{"analogue_anchor","learned_pair_aligned"}))
    table=fit_scores(all_scores,pairs,[0])
    out=ROOT/"score"/name
    out.mkdir(exist_ok=True,parents=True)
    table.to_csv(out/"paired.csv",index=False)
    files=phases(all_scores)
    files.to_csv(out/"file_scores.csv",index=False)
    files.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute.csv")
    curves(all_scores,out,0,set(data.arm)&set(NAMES)|{"native","simple_refit"})
    save_receipt(out,"receipt.json",code=sha_file(__file__),inputs={
        str(i.relative_to(ROOT.parent)):sha_file(i/"receipt.json") for i in (root,*ids)},
        new_native_denoises=0,new_confirmation_opened=0)
    print(table.query("scope=='measured_original' and metric=='mse' and view=='full' and rate==0")
          [["arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument("name",choices=("components","learned_retrieval"))
    score(c.parse_args().name)
