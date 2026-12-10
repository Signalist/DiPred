"""Score held query timing and observed-loss tests against the identical future-only fit."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_episode import FITS, ROOT
from fit_horizon_state import save_receipt, verify
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES
from score_episode import score
from score_window import assert_common

NAMES.update(
    query_anchor="Same frozen anchor",
    query_causal="Causal physical-lag query",
    query_timestamp_only="Physical-lag tag only",
    query_causal_moment="Causal direct moment",
    query_causal_mispaired="Causal mismatched support",
    dual_anchor="Same frozen anchor",
    dual_signed="Observed auxiliary loss",
    dual_moment="Observed loss, direct moment",
    dual_mispaired="Observed loss, mismatched support",
)


def run(family, role):
    folder = ROOT / f"{family}_fit" / f"{role}_42"
    where = ROOT / "score" / f"{family}_{role}_42"
    prior = FITS / f"{role}_prefix_42_480"
    primary, anchor, controls = {
        "query": ("query_causal", "query_anchor", ("query_causal_moment", "query_causal_mispaired")),
        "dual": ("dual_signed", "dual_anchor", ("dual_moment", "dual_mispaired")),
    }[family]
    common = [240, 480]
    if (where / "receipt.json").exists():
        scored = verify(where)
        assert scored["inputs"][str(folder.relative_to(ROOT.parent))] == sha_file(folder / "receipt.json")
    else:
        score([folder], where, primary, anchor, common, False)
    left = checked(folder, "physical_leads.csv.gz")
    original = checked(prior, "physical_leads.csv.gz")
    key = ["scope", "file", "rate", "boundary", "lead", "seed"]
    actual = left[left.arm.eq(anchor)].set_index(key).mse.sort_index()
    expected = original[original.arm.eq("episode_anchor")].set_index(key).mse.sort_index()
    pd.testing.assert_series_equal(actual, expected, rtol=1e-7, atol=1e-12)
    data = pd.concat([left, original], ignore_index=True)
    assert_common(data)
    pairs = list(zip((primary, *controls), ("ridge_signed", "direct_moment", "ridge_mispaired")))
    paired = fit_scores(data, pairs, common)
    paired.to_csv(where / "matched_original.csv", index=False)
    print(paired.query("view=='full' and rate==0 and metric=='mse' and checkpoint==480")
          [["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]]
          .round(4).to_string(index=False), flush=True)
    score_receipt = where / "receipt.json"
    save_receipt(where, "comparison_receipt.json", code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT)): sha_file(p / "receipt.json") for p in (folder, prior)},
                 score=sha_file(score_receipt), identical_anchor=True,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=("query", "dual"))
    cli.add_argument("role", choices=("mixed", "measured"))
    args = cli.parse_args()
    run(args.family, args.role)
