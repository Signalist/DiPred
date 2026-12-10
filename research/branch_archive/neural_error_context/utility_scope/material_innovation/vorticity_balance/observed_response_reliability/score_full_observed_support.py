"""Pair common-clock and restored-past results at identical physical targets."""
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

NAMES.update(common_only="Common observed samples", all_observed="Complementary observed samples")


def main():
    folder = ROOT / "complementary_observations"
    out = ROOT / "score" / "complementary_observations"
    out.mkdir(exist_ok=True,parents=True)
    raw = checked(folder,"physical_leads.csv.gz")
    ref, more, proofs = references()
    confirm_anchor(raw,ref,"episode_anchor")
    anchors, ids = old()
    data = pd.concat((raw,*more,anchors),ignore_index=True)
    assert_common(data)
    candidates = ("response_anchor","response_parallel","response_signed","direct_moment","signed_patch",*REFS)
    pairs = [("all_observed",k) for k in ("common_only",*candidates)]
    pairs += [("common_only",k) for k in ("response_anchor","response_parallel","direct_moment")]
    table = fit_scores(data,pairs,list(STEPS))
    table.to_csv(out/"paired.csv",index=False)
    files = phases(data)
    files.to_csv(out/"file_scores.csv",index=False)
    files.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute.csv")
    risk = checked(folder,"past_target_risks.csv.gz")
    dims = ["scope","rate","cut","lead"]
    late = risk.groupby(dims+["file","arm"]).mse.mean().groupby(level=dims+["arm"]).mean().unstack("arm")
    late.assign(extra_gain_pct=100*(1-late.all_observed/late.common_only)).to_csv(out/"past_skill.csv")
    dims = ["scope","rate"]
    grouped = risk.groupby(dims+["file","arm"]).mse.mean().groupby(level=dims+["arm"]).mean().unstack("arm")
    print(grouped.assign(extra_gain_pct=100*(1-grouped.all_observed/grouped.common_only)).round(7))
    curves(data,out,STEPS[-1],{"all_observed","common_only","response_anchor","response_parallel",
                               "native","simple_refit","signed_patch","measured_clock_reference"})
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (folder,*proofs,*ids)},
                 new_native_denoises=0,new_confirmation_opened=0)
    latest = STEPS[-1]
    q = table.query("scope=='measured_original' and view=='full' and metric=='mse' and checkpoint==@latest")
    print(q[["arm","reference","rate","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
