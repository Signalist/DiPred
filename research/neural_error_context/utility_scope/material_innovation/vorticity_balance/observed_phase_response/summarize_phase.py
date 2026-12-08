"""Pair the observed diagnostics and render all real forecast leads."""

from fit_response import ARMS, BASE, DRIVEN, PROBE, ROOT, STEPS

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_horizon_state import save_receipt
from score_components import checked

OUT = ROOT/"summary"
LABELS = {
    "native":"Native DiPred",
    "simple_refit":"SimpleRes refit",
    "pure_history":"Strict history",
    BASE:"Frozen strong blend",
    "matched_parallel":"Earlier matched direct",
    "phase_response":"Observed phase response",
    "rotated_response":"Rotated input response",
    "forecast_motion":"Matched forecast motion",
    "reordered_support":"Reordered observed response",
}


def observed_pairs(raw):
    keys = ["split","medium","rate"]
    expanded = pd.concat((raw,raw.assign(rate=0)),ignore_index=True)
    scores = expanded.groupby([*keys,"group","file","arm"])[["shrunken_mse","base_mse"]].mean()
    paired = scores.unstack("arm")
    rng = np.random.default_rng(55203)
    result = []
    for tags,table in paired.groupby(level=keys):
        mse = table["shrunken_mse"]
        for other in ("rotated","motion","prior_error"):
            effect = 100*(1-mse.phase/mse[other])
            groups = effect.groupby(level="group")
            counts,sums = groups.size().to_numpy(),groups.sum().to_numpy()
            draws = rng.integers(0,len(counts),size=(4000,len(counts)))
            low,high = np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975])
            result.append(dict(zip(keys,tags),arm="phase",reference=other,effect_pct=effect.mean(),
                               group_lo=low,group_hi=high,files=len(effect),groups=len(counts)))
    return pd.DataFrame(result)


def figures(fit,baseline):
    actual = checked(fit,"physical_leads.csv.gz")
    prior = checked(baseline,"physical_leads.csv.gz")
    external = set(LABELS)-set(ARMS)-{BASE}
    table = pd.concat((actual,prior[prior.arm.isin(external)]),ignore_index=True)
    raw = []
    for step in STEPS:
        complete = table[table.checkpoint.isin((0,step))]
        for (scope,rate),data in complete.groupby(["scope","rate"]):
            stats = data.groupby(["arm","file","lead"]).mse.mean().groupby(level=["arm","lead"]).mean()
            curve = stats.unstack("arm")
            render(curve,LABELS,OUT/f"{scope}_{rate}_{step}")
            raw.append(curve.reset_index().assign(scope=scope,rate=rate,checkpoint=step))
    pd.concat(raw,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    all_png = sorted(OUT.glob("*.png"))
    assert len(all_png)==16
    for file in all_png:
        with Image.open(file) as image:
            assert image.size==(1500,600)


def run():
    OUT.mkdir(exist_ok=True)
    fit = ROOT/"future_fit"
    baseline = DRIVEN/"42_240"
    pairs = observed_pairs(checked(PROBE,"transfer_by_window.csv.gz"))
    pairs.to_csv(OUT/"observed_paired.csv",index=False)
    figures(fit,baseline)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),fit=sha_file(fit/"receipt.json"),
                 observed=sha_file(PROBE/"receipt.json"),baseline=sha_file(baseline/"receipt.json"),
                 new_native_denoises=0,new_confirmation_opened=0)
    print(pairs.query('split=="held" and rate==0').round(5).to_string(index=False))


if __name__=="__main__":
    run()
