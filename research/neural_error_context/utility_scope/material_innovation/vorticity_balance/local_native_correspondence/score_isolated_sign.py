"""Score a sign-only refit with unchanged amplitude and orthogonal correction."""
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from isolated_sign import ROOT
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES,curves
from score_episode import old
from score_window import assert_common

NAMES.update(same_point_action="Frozen point correction",isolated_action_point="Point-refit sign",
             isolated_action_sign="Direction-supervised sign",isolated_action_shuffled="Shuffled direction refit")


def main():
    original=ROOT/"isolated_sign"
    out=ROOT/"score"/"isolated_sign"
    out.mkdir(exist_ok=True,parents=True)
    data=checked(original,"physical_leads.csv.gz")
    references,refs=old()
    combined=pd.concat((data,references),ignore_index=True)
    assert_common(combined)
    pairs=[("isolated_action_sign",ref) for ref in
           ("same_point_action","isolated_action_point","isolated_action_shuffled")]
    scores=fit_scores(data,pairs,[120,240])
    scores.to_csv(out/"paired.csv",index=False)
    curves(combined,out,240,set(data.arm)|{"native","simple_refit","strong_fixed"})
    save_receipt(out,"receipt.json",code=sha_file(__file__),source=sha_file(original/"receipt.json"),
                 baselines={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in refs},
                 new_native_denoises=0,new_confirmation_opened=0)
    print(scores.query("scope=='measured_original' and metric=='mse' and view=='full' and rate==0")
          [["checkpoint","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
