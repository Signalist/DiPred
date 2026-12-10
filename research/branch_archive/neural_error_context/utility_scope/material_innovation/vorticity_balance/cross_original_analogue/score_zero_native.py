"""Compare the direct serving branches, trained with and without Native fields."""
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_pair_state import ROOT,STEPS
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES,curves
from score_episode import old
from score_medium import METRICS,phases
from score_window import assert_common

NAMES.update(zero_history_anchor="Strict history forecast",zero_pair_aligned="Full history-only pair-trained head",
             zero_pair_mse="Full history-only point head",pair_aligned="Full Native-aware pair-trained head",
             pair_mse="Native-aware point head",pair_history_query="Native-aware center and history query",
             analogue_anchor="Frozen Native-aware point")


def run():
    zero=ROOT/"strict_zero_native"
    explicit=ROOT/"fits"/"measured_42"
    previous,ids=old()
    names=("pair_aligned","pair_mse","pair_history_query","analogue_anchor")
    refs=checked(explicit,"physical_leads.csv.gz").query("arm in @names")
    data=pd.concat((checked(zero,"physical_leads.csv.gz"),refs,previous),ignore_index=True)
    assert_common(data)
    pairs=[("pair_aligned",k) for k in ("zero_pair_aligned","zero_pair_mse","zero_history_anchor","pair_history_query")]
    pairs.extend((("zero_pair_aligned","zero_pair_mse"),("zero_pair_aligned","zero_history_anchor"),
                  ("zero_pair_aligned","analogue_anchor")))
    score=fit_scores(data,pairs,list(STEPS))
    out=ROOT/"score"/"strict_zero_native"
    out.mkdir(exist_ok=True,parents=True)
    score.to_csv(out/"paired.csv",index=False)
    files=phases(data)
    files.to_csv(out/"file_scores.csv",index=False)
    files.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute.csv")
    curves(data,out,STEPS[-1],set(names)|{"zero_history_anchor","zero_pair_aligned","zero_pair_mse","native","simple_refit"})
    save_receipt(out,"receipt.json",code=sha_file(__file__),inputs={
        str(i.relative_to(ROOT.parent)):sha_file(i/"receipt.json") for i in (zero,explicit,*ids)},
        new_native_denoises=0,new_confirmation_opened=0)
    print(score.query("scope=='measured_original' and checkpoint==960 and rate==0 and metric=='mse' and view=='full'")
          [["arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
