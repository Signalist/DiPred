"""Keep physical references fixed and estimate the density-by-observed-error interaction."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from density_model import ARMS, DENSITIES
from fit_coverage_density import OUT, ROOT
from fit_horizon_state import save_receipt
from fit_pair_correction import OUT as PAIRED
from fit_phase_error import OUT as PHASE
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_coverage import compare
from score_decoder import fit_table
from score_dictionary import BASELINES, NAMES, curves
from score_grouped import grouped_bounds
from score_medium import METRICS, phases
from score_supervised import later_only
from score_window import assert_common

NAMES.update(sparse_paired_error="Original windows with observed error",
             sparse_direct="Original windows with direct readout",
             dense_paired_error="Denser windows with observed error",
             dense_direct="Denser windows with direct readout",
             issued_experts="Frozen expert mixture", span_anchor="Frozen learned combination",
             phase_paired="Earlier constrained phase readout")
LABELS = tuple(f"{d}_{m}" for d in DENSITIES for m in ARMS)
REFERENCES = (*BASELINES, "empirical_replayed", "issued_experts", "span_anchor", "phase_paired")


def factorial(values):
    ids = ["scope","group","file","rate","boundary","lead"]
    result = []
    for step in (240,480):
        selected = values[values.arm.isin((*LABELS,"issued_experts")) &
                          values.checkpoint.isin((0,step))]
        p = selected.groupby(ids+["arm"]).mse.mean().unstack()
        gain = (p.dense_direct-p.dense_paired_error)-(p.sparse_direct-p.sparse_paired_error)
        combined = p.assign(interaction=p.issued_experts-gain).reset_index()
        for part, table in (("full",combined),("first",combined[combined.lead.eq(1)]),
                            ("2–20",combined[combined.lead.gt(1)])):
            sizes = ["scope","group","file","rate"]
            by_file = table.groupby(sizes)[["issued_experts","interaction"]].mean().reset_index()
            for name, q in by_file.groupby("scope"):
                direction = q.rename(columns={"scope":"domain","rate":"clock"}).melt(
                    id_vars=["domain","group","file","clock"],
                    value_vars=["issued_experts","interaction"], var_name="label",value_name="mse")
                bounds,n = grouped_bounds(direction, "mse", "interaction", "issued_experts")
                for r in compare(direction,"mse","interaction","issued_experts"):
                    if r["domain"] != "macro":
                        result.append(dict(scope=name, checkpoint=step, region=part,
                                           group_lo=bounds[0,r["rate"]], group_hi=bounds[1,r["rate"]],
                                           groups=n, **r))
    return pd.DataFrame(result)


def run(seeds):
    roots = [OUT/str(s) for s in seeds]
    values = [checked(path,"physical_leads.csv.gz") for path in roots]
    old = PAIRED/"42"
    phase = PHASE/"42"
    previous = checked(old,"physical_leads.csv.gz")
    for a in values:
        anchor_parity(a,previous,"issued_experts","issued_experts")
    legacy, _, _, parents = fit_table()
    controls = pd.concat((legacy[legacy.arm.isin(REFERENCES)],
                          previous[previous.arm.eq("span_anchor")],
                          checked(phase,"physical_leads.csv.gz").query(
                              "arm=='phase_paired' and checkpoint==480").assign(checkpoint=0)),ignore_index=True)
    whole = pd.concat((*values,controls),ignore_index=True)
    assert_common(whole)
    pairs = [(a,ref) for a in LABELS for ref in REFERENCES]
    pairs += [(f"dense_{a}",f"sparse_{a}") for a in ARMS]
    pairs += [(f"{v}_paired_error",f"{v}_direct") for v in DENSITIES]
    out = ROOT/("scores_"+"_".join(map(str,seeds)))
    out.mkdir(exist_ok=True)
    stats = pd.concat((fit_scores(whole,pairs,(240,480)),later_only(whole,pairs)),ignore_index=True)
    stats.to_csv(out/"paired.csv",index=False)
    factor = factorial(whole)
    factor.to_csv(out/"interaction.csv",index=False)
    table = phases(whole)
    table.to_csv(out/"file_scores.csv",index=False)
    table.groupby(["scope","arm","rate","checkpoint"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    joint = pd.concat([checked(p,"signed_leads.csv.gz") for p in roots],ignore_index=True)
    np.testing.assert_allclose(joint.reference_mse-joint.twice_alignment+joint.action_energy,
                               joint.corrected_mse,rtol=3e-6,atol=2e-9)
    g = ["scope","rate","seed","arm"]
    e = ["reference_mse","twice_alignment","action_energy","corrected_mse"]
    parts = (("full",joint),("first",joint[joint.lead.eq(1)]),("late5",joint[joint.lead.ge(16)]))
    signed = pd.concat([p.groupby(g+["file"])[e].mean().groupby(level=g).mean().assign(region=k)
                        for k,p in parts])
    signed.to_csv(out/"signed_utility.csv")
    if len(seeds)>1:
        for seed,v in zip(seeds,values):
            single = pd.concat((v,controls),ignore_index=True)
            fit_scores(single,pairs,(240,480)).to_csv(out/f"seed_{seed}.csv",index=False)
            factorial(single).to_csv(out/f"interaction_{seed}.csv",index=False)
    curves(whole,out,480,{"native","simple_refit","issued_experts","span_anchor",*LABELS})
    save_receipt(out,"receipt.json",code=sha_file(Path(__file__)),
                 dependencies={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json")
                               for p in (*roots,old,phase,*parents)},
                 new_native_denoises=0,new_confirmation_opened=0)
    q = stats.query("view=='full' and checkpoint==480 and rate==0 and metric=='mse'")
    print(q[q.reference.isin(("issued_experts",*LABELS))][
          ["scope","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)
    print(factor.query("checkpoint==480 and region=='full' and rate==0")[
        ["scope","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,choices=(42,7,109),nargs="+",default=[42])
    run(cli.parse_args().seeds)
