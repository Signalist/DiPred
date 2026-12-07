"""Summarize angular diagnostics and nested ensemble against matched physical references."""

import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_direction_readout import MEDIA, ROOT
from fit_horizon_state import save_receipt
from fit_nested_ensemble import ARMS, OUT, STEPS
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves, frozen_refs
from score_medium import METRICS, phases
from score_window import assert_common

NAMES.update(ensemble_anchor="Frozen seed anchor",ensemble_signed="Nested signed ensemble",
             ensemble_raw="Nested raw ensemble",ensemble_no_hidden="Nested no-hidden ensemble",
             ensemble_mismatched="Nested mismatched ensemble",ensemble_free="Nested free readout",
             ensemble_source_linear="Source-fitted component mix",ensemble_measured_expert="Fixed measured head",
             ensemble_numerical_expert="Fixed numerical head",ensemble_measured_direct="Fixed measured direct",
             ensemble_numerical_direct="Fixed numerical direct")
OLD=("native","simple_refit","strong_fixed","complement_native","measured_clock_reference",
     "measured_hidden_reference","ordinary_ridge","empirical_replayed","published_combination")
FIXED=("ensemble_anchor","ensemble_source_linear","ensemble_measured_expert","ensemble_numerical_expert",
       "ensemble_measured_direct","ensemble_numerical_direct")


def nested(seeds, budget):
    paths = [OUT/f"{s}_{budget}" for s in seeds]
    raw = [checked(p,"physical_leads.csv.gz") for p in paths]
    previous, roots = frozen_refs()
    data = pd.concat((*raw,previous),ignore_index=True)
    assert_common(data)
    pairs = [(a,b) for a in ARMS for b in (*FIXED,*OLD)]
    pairs.extend((a,b) for i,a in enumerate(ARMS) for b in ARMS[i+1:])
    pairs.extend((a,b) for a,b in (("ensemble_measured_expert","ensemble_measured_direct"),
                                   ("ensemble_numerical_expert","ensemble_numerical_direct"),
                                   ("ensemble_source_linear","ensemble_anchor")))
    where = ROOT/"score"/f"ensemble_{'_'.join(map(str,seeds))}_{budget}"
    where.mkdir(exist_ok=True,parents=True)
    steps = [s for s in STEPS if s<=budget]
    report = fit_scores(data,pairs,steps)
    report.to_csv(where/"paired.csv",index=False)
    for seed,frame in zip(seeds,raw):
        if len(seeds)>1:
            fit_scores(pd.concat((frame,previous),ignore_index=True),pairs,steps).to_csv(where/f"seed_{seed}.csv",index=False)
    full = phases(data)
    full.to_csv(where/"file_scores.csv",index=False)
    full.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(where/"absolute_scores.csv")
    curves(data,where,budget,set(data.arm))
    save_receipt(where,"receipt.json",code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*paths,*roots)},
                 new_native_denoises=0,new_confirmation_opened=0)
    print(report.query("checkpoint==@budget and view=='full' and metric=='mse' and rate==0 and arm=='ensemble_signed'")
          [["scope","reference","effect_pct","file_lo","file_hi"]].round(4).to_string(index=False),flush=True)


def orientation(role):
    origin = ROOT/f"orientation/{role}_42"
    data = checked(origin,"physical_leads.csv.gz")
    out = ROOT/"score"/f"orientation_{role}_42"
    out.mkdir(exist_ok=True,parents=True)
    variants = ["orientation_anchor","observed_raw","observed_unsigned","observed_mismatched","observed_axis"]
    pairs = [("observed_signed",v) for v in variants]
    pairs.extend((v,"orientation_anchor") for v in variants if v!="orientation_anchor")
    summary = fit_scores(data,pairs,[0])
    summary.to_csv(out/"paired.csv",index=False)
    oracle = checked(origin,"projection_oracles.csv.gz")
    columns = [c for c in oracle if c.endswith("_gain")]
    features = ("reference_mse","direction_energy",*columns)
    key = ["scope","variant","rate","block"]
    risk = oracle.groupby(key+["file"])[list(features)].mean().groupby(level=key).mean()
    for column in columns:
        risk[column+"_pct"] = 100*risk[column]/risk.reference_mse
    risk.to_csv(out/"by_block.csv")
    key = ["scope","variant","rate"]
    pooled = oracle.groupby(key+["file"])[list(features)].mean().groupby(level=key).mean()
    combined = pooled.groupby(level=key[:-1]).mean()
    for column in columns:
        combined[column+"_pct"] = 100*combined[column]/combined.reference_mse
    combined.to_csv(out/"by_scope.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),inputs=sha_file(origin/"receipt.json"),
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("nested","orientation"))
    cli.add_argument("--role",choices=MEDIA,default="measured")
    cli.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    cli.add_argument("--steps",choices=STEPS,type=int,default=480)
    args = cli.parse_args()
    if args.mode=="nested":
        nested(args.seeds,args.steps)
    else:
        orientation(args.role)
