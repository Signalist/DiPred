"""Decompose whether a better historical proxy recovers stronger future directions."""
import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_response_reliability import ROOT
from score_components import checked

KEY = ["scope","file","group","boundary","rate"]
PHYSICAL = ["reference_mse","twice_alignment","energy","updated_mse"]


def run():
    observed = ROOT/"nested_observations"
    forecast = ROOT/"nested_correction"
    p = checked(observed,"past_target_risks.csv.gz")
    short = p.groupby(KEY+["arm"]).mse.mean().unstack("arm")
    short["short_gain"] = short.common_only-short.all_observed
    raw = checked(forecast,"signed_utility.csv.gz").query("checkpoint==480 and region=='whole'")
    assert not raw.duplicated(KEY+["arm"]).any()
    long = raw.set_index(KEY+["arm"])[PHYSICAL].unstack("arm")
    a, b = (long.xs(k,axis=1,level="arm") for k in ("all_observed","common_only"))
    assert a.index.equals(b.index)
    assert a.index.equals(short.index)
    # The scorer reconstructs the fixed point from the FP32 correction.
    np.testing.assert_allclose(a.reference_mse,b.reference_mse,atol=5e-10,rtol=1e-6)
    net = b.updated_mse-a.updated_mse
    alignment = a.twice_alignment-b.twice_alignment
    energy = a.energy-b.energy
    np.testing.assert_allclose(net,b.reference_mse-a.reference_mse+alignment-energy,
                               atol=2e-9,rtol=2e-5)
    result = short.assign(base=a.reference_mse,future_gain=net,change_alignment=alignment,change_energy=energy)
    path = ROOT/"short_to_future"
    path.mkdir(exist_ok=True)
    result.reset_index().to_csv(path/"window_decomposition.csv",index=False)
    by = result.groupby(["scope","rate","file"]).mean()
    out = by.groupby(level=[0,1]).mean()
    for k in ("future_gain","change_alignment","change_energy"):
        out[k+"_pct"] = 100*out[k]/out.base
    association = by.groupby(level=[0,1]).apply(
        lambda g:g.short_gain.rank().corr(g.future_gain.rank()))
    out.assign(file_rank_correlation=association).to_csv(path/"summary.csv")
    save_receipt(path,"receipt.json",code=sha_file(__file__),inputs={
        str(p.relative_to(ROOT)):sha_file(p/"receipt.json") for p in (observed,forecast)},
        new_native_denoises=0,new_confirmation_opened=0)
    print(out.assign(file_rank_correlation=association).round(7).to_string(),flush=True)


if __name__ == "__main__":
    run()
