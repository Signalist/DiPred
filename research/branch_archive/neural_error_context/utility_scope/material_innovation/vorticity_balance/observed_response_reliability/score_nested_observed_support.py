"""Compare exactly nested observation support on future physical fields."""
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_response_reliability import ROOT, STEPS
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_episode import REFS, old
from score_medium import METRICS, phases
from score_response_followup import references
from score_response_reliability import confirm_anchor
from score_window import assert_common

NAMES.update(all_observed="Common plus measured support",common_only="Identical common descriptors")


def main():
    path = ROOT/"nested_correction"
    x = checked(path,"physical_leads.csv.gz")
    direct, more, proofs = references()
    refs, ids = old()
    confirm_anchor(x,direct,"episode_anchor")
    archive = pd.concat([x,*more,refs],ignore_index=True)
    assert_common(archive)
    out = ROOT/"score"/"nested_correction"
    out.mkdir(exist_ok=True,parents=True)
    pairs = [("all_observed",k) for k in ("common_only","response_anchor","direct_moment",
                                        "response_parallel","response_signed","signed_patch",*REFS)]
    summary = fit_scores(archive,pairs,list(STEPS))
    summary.to_csv(out/"paired.csv",index=False)
    files = phases(archive)
    files.to_csv(out/"file_scores.csv",index=False)
    files.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute.csv")
    curves(archive,out,STEPS[-1],{"all_observed","common_only","response_anchor","response_parallel",
                                   "native","simple_refit","signed_patch","measured_clock_reference"})
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json")
                         for p in (path,ROOT/"nested_observations",*proofs,*ids)},
                 new_native_denoises=0,new_confirmation_opened=0)
    limit = STEPS[-1]
    row = summary.query("scope=='measured_original' and checkpoint==@limit and view=='full' and metric=='mse'")
    print(row[["reference","rate","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
