"""Score paired direction readouts against frozen physical and matched controls."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_direction_readout import CLOCK, MEDIA, ROOT, STEPS
from fit_horizon_state import save_receipt
from observed_response import ARMS
from physical_scores import fit_scores
from score_components import checked
from score_medium import METRICS, phases
from score_window import assert_common, joint_references

BASELINES = ("response_anchor", "response_frozen_terminal", "response_anchor_terminal",
             "response_unscaled_state", "response_source_scalar", "strong_fixed", "native",
             "simple_refit", "published_combination", "empirical_replayed", "ordinary_ridge",
             "complement_native", "measured_hidden_reference", "measured_clock_reference")
NAMES = {
    "native":"Native DiPred", "simple_refit":"SimpleRes", "strong_fixed":"Frozen strong direct",
    "response_anchor":"Frozen Native remainder", "response_frozen_terminal":"Fixed terminal readout",
    "response_source_scalar":"Source-fitted scalar", "response_signed":"Signed observed response",
    "response_unsigned":"Unsigned observed response", "response_raw":"Raw observed response",
    "response_mismatched":"Mismatched observed response", "response_scale":"Scale-only readout",
    "response_free":"Free-vector readout", "measured_clock_reference":"Three-seed measured terminal",
}


def frozen_refs():
    references, provenance = joint_references()
    use = {"native","strong_fixed","simple_refit","complement_native","empirical_replayed",
           "published_combination","ordinary_ridge","measured_hidden_reference"}
    before = references[references.arm.isin(use)]
    before = before[(before.checkpoint==0)|(before.checkpoint==960)].assign(checkpoint=0)
    directed = [CLOCK/f"measured_{s}" for s in (42,7,109)]
    historical = pd.concat([checked(path,"physical_leads.csv.gz").query("arm=='clock_matched' and checkpoint==960")
                           for path in directed],ignore_index=True)
    historical = historical.assign(arm="measured_clock_reference",checkpoint=0)
    return pd.concat((before,historical),ignore_index=True),[*provenance,*directed]


def curves(data, out, step, active):
    rows = []
    plot = [a for a in NAMES if a in active]
    show = data[data.arm.isin(plot) & data.checkpoint.isin((0, step))]
    for (scope,rate), p in show.groupby(["scope","rate"]):
        g = p.groupby(["file","arm","lead","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
        table = g.groupby(level=["arm","lead"]).mean().unstack("arm")
        assert table.index.tolist()==list(range(1,21))
        render(table,{a:NAMES[a] for a in plot},out/f"{scope}_{rate}")
        rows.append(table.reset_index().assign(scope=scope,rate=rate))
    pictures = list(out.glob("*.png"))
    assert len(pictures)==4*data.scope.nunique() and all(Image.open(p).size==(1500,600) for p in pictures)
    pd.concat(rows,ignore_index=True).to_csv(out/"curves.csv",index=False)


def run(medium, seeds, budget):
    paths = [ROOT/f"fits/{medium}_{seed}_{budget}" for seed in seeds]
    parts = [checked(x,"physical_leads.csv.gz") for x in paths]
    raw = pd.concat(parts,ignore_index=True)
    old, provenance = frozen_refs()
    data = pd.concat((raw,old),ignore_index=True)
    assert_common(data)
    active = set(data.arm)
    performed = [a for a in ARMS if a in active]
    pairs = [(a,b) for a in performed for b in BASELINES if b in active]
    pairs.extend((a,b) for i,a in enumerate(performed) for b in performed[i+1:])
    pairs.extend(("response_frozen_terminal",b) for b in ("strong_fixed","response_anchor","measured_clock_reference"))
    pairs.extend(("response_source_scalar",b) for b in ("response_anchor","response_unscaled_state"))
    points = [v for v in STEPS if v<=budget]
    out = ROOT/"score"/f"{medium}_{'_'.join(map(str,seeds))}_{budget}"
    out.mkdir(exist_ok=True,parents=True)
    report = fit_scores(data,pairs,points)
    report.to_csv(out/"paired.csv",index=False)
    if len(seeds)>1:
        for s,p in zip(seeds,parts):
            fit_scores(pd.concat((p,old),ignore_index=True),pairs,points).to_csv(out/f"seed_{s}.csv",index=False)
    stat = phases(data)
    stat.to_csv(out/"file_scores.csv",index=False)
    stat.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    utility = pd.concat([checked(x,"signed_utility.csv.gz") for x in paths],ignore_index=True)
    levels = ["scope","arm","region","checkpoint","rate"]
    moments = ["reference_mse","twice_alignment","energy","updated_mse"]
    utility.groupby(levels+["file"])[moments].mean().groupby(level=levels).mean().to_csv(out/"signed_utility.csv")
    observed = pd.concat([checked(x,"observed_short_forecast.csv.gz") for x in paths],ignore_index=True)
    phases_short = ["scope","cut","sample_lead","rate"]
    short = observed.groupby(phases_short+["file"])[["short_mse","persistence_mse"]].mean().groupby(level=phases_short).mean()
    short.assign(reduction_pct=100*(1-short.short_mse/short.persistence_mse)).to_csv(out/"observed_short_forecast.csv")
    curves(data,out,budget,active)
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*paths,*provenance)},
                 new_native_denoises=0,new_confirmation_opened=0)
    view = "view=='full' and rate==0 and metric=='mse' and checkpoint==@budget and arm=='response_signed'"
    print(report.query(view)[["scope","reference","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=MEDIA,default="measured")
    cli.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    cli.add_argument("--steps",type=int,choices=STEPS,default=480)
    opts = cli.parse_args()
    run(opts.role,opts.seeds,opts.steps)
