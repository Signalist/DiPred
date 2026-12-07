"""Score high-band readouts against the same frozen base and strong references."""
import pandas as pd

from acquire_poitiers import sha_file
from fit_episode import FITS
from fit_horizon_state import save_receipt
from fine_stage_readout import ARMS, ROOT, STEPS
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_episode import old
from score_medium import phases
from score_stage_directions import anchors
from score_window import assert_common


def main():
    fine = ROOT / "fine" / "mixed_42"
    direct = FITS / "mixed_prefix_42_480"
    stage = ROOT / "fits" / "mixed_42"
    signed = ROOT.parent / "local_native_correspondence" / "signed" / "mixed_42"
    first, control, stages, matched = (
        checked(path, "physical_leads.csv.gz") for path in (fine, direct, stage, signed)
    )
    base = anchors(first, "fine_anchor")
    for table, anchor in ((control, "episode_anchor"), (stages, "stage_anchor")):
        pd.testing.assert_series_equal(base, anchors(table, anchor), rtol=1e-7, atol=1e-12)
    refs, proofs = old()
    data = pd.concat([
        first, control[control.arm.isin(("direct_moment", "ridge_signed", "ridge_mispaired"))],
        stages[~stages.arm.eq("stage_anchor")], matched[matched.arm.eq("signed_patch")], refs,
    ], ignore_index=True)
    assert_common(data)
    pairs = [(arm, ref) for arm in ARMS for ref in sorted(set(data.arm) - {arm})]
    scores = fit_scores(data, pairs, list(STEPS))
    out = ROOT / "score" / "fine_mixed_42"
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "paired.csv", index=False)
    phases(data).to_csv(out / "file_scores.csv", index=False)
    NAMES.update(fine_anchor="Frozen strong point", fine_signed="Signed observed fine error",
                 fine_absolute="Absolute observed fine error", fine_mismatch="Mismatched fine error",
                 fine_history_query="History fine query")
    shown = {*ARMS, "fine_anchor", "native", "simple_refit", "direct_moment", "signed_patch"}
    curves(data, out, STEPS[-1], shown)
    save_receipt(out, "receipt.json", code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)): sha_file(p / "receipt.json")
                         for p in (fine, direct, stage, signed, *proofs)},
                 new_native_denoises=0, new_confirmation_opened=0)
    print(scores.query("scope == 'measured_original' and checkpoint == 480 and view == 'full'"
                       " and rate == 0 and metric == 'mse' and arm == 'fine_signed'")
          [["reference", "effect_pct", "group_lo", "group_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
