"""Compare original-wise risk training on unchanged held physical windows."""

import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_joint_risk import ROOT as PARENT
from fit_robust_originals import ROOT, ARMS, STEPS
from fit_projected_support import ROOT as PROJECTION
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_window import assert_common

NAMES.update(relative_mean="Equal original-wise relative MSE", relative_risk_spread="Original-risk variance penalty",
             signed_projection="Pooled physical MSE", source_inverse="Unchanged inverse MSE")


def run():
    folder = ROOT / "42_480"
    proj = PROJECTION / "42_480"
    main = PARENT / "fits/42_960"
    a = checked(folder, "physical_leads.csv.gz")
    b = checked(proj, "physical_leads.csv.gz").query("arm=='signed_projection'")
    native = checked(main, "physical_leads.csv.gz").query("arm=='native'")
    q = pd.concat((a, b, native), ignore_index=True)
    assert_common(q)
    out = ROOT / "score"
    out.mkdir(exist_ok=True, parents=True)
    pairs = [(k, j) for k in ARMS for j in ("source_inverse", "signed_projection")]
    pairs.append(("relative_risk_spread", "relative_mean"))
    values = fit_scores(q, pairs, STEPS)
    values.to_csv(out / "paired.csv", index=False)
    keep = q[q.checkpoint.isin((0, 480))].groupby(["scope", "rate", "group", "file", "arm"]).mse.mean().unstack()
    effect = 100 * (1 - keep.div(keep.source_inverse, axis=0))
    effect.to_csv(out / "file_gains.csv")
    effect.groupby(level=[0, 1])[list(ARMS) + ["signed_projection"]].quantile([.1, .5, .9]).to_csv(
        out / "file_gain_quantiles.csv"
    )
    curves(q, out, 480, {"native", "source_inverse", "signed_projection", *ARMS})
    save_receipt(out, "receipt.json", code=sha_file(__file__), current=sha_file(folder / "receipt.json"),
                 point_training=sha_file(proj / "receipt.json"), native_source=sha_file(main / "receipt.json"),
                 new_native_denoises=0, new_confirmation_opened=0)
    q = values.query("metric=='mse' and view=='full' and rate==0 and checkpoint==480")
    print(q[["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(6).to_string(index=False),
          flush=True)


if __name__ == "__main__":
    run()
