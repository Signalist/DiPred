"""Score coordinate, risk and expert alternatives with identical physical targets."""

import argparse
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from experts_model import ARMS as EXPERTS
from fit_conditioned import PREVIOUS, ROOT
from fit_horizon_state import save_receipt
from metric_model import ARMS as METRIC
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_direction_readout import NAMES, curves
from score_medium import METRICS, phases
from score_window import assert_common

FAMILIES = {
    "metric": (METRIC,"observed_metric"),
    "risk": (("conditioned_fractional","clock_only_fractional"),"conditioned_fractional"),
    "experts": (EXPERTS,"expert_aligned"),
}
NAMES.update(frozen="Frozen inverse MSE", observed_metric="Observed velocity coordinates",
             rotated_metric="Rotated coordinates", unit_metric="Physical coordinates",
             conditioned="Observed conditioning", clock_only="Clock-only conditioning",
             conditioned_fractional="Conditioned relative-risk training", clock_only_fractional="Clock-only relative-risk training",
             expert_aligned="Observed expert combination", expert_clock="Clock-only expert combination",
             expert_motion="Motion expert combination", expert_frozen="Frozen corrections with learned combination")


def run(kind, seeds):
    root = {"metric":"metric_fits","risk":"risk_fits","experts":"expert_fits"}[kind]
    paths = [ROOT/root] if kind=="risk" else [ROOT/root/str(seed) for seed in seeds]
    baseline = ROOT/"fits"/"42"
    fixed = PREVIOUS/"coverage"
    coverage = checked(fixed,"physical_leads.csv.gz")
    refs, _, _, parents = fit_table()
    old = refs[refs.arm.isin(("native","simple_refit","native_neural","history_neural","source_lead_blend","published_fforma6"))]
    cond = checked(baseline,"physical_leads.csv.gz")
    overhead = pd.concat((old, cond[cond.arm.isin(("conditioned","clock_only","motion_fingerprint","within_medium_shuffle"))],
                          coverage[coverage.arm.str.startswith("source_")]),ignore_index=True)
    current = [checked(folder,"physical_leads.csv.gz") for folder in paths]
    for frame in current:
        anchor_parity(frame,coverage,"frozen","frozen")
    data = pd.concat((*current,overhead),ignore_index=True)
    assert_common(data)
    arms, candidate = FAMILIES[kind]
    pairs = [(arm,"frozen") for arm in arms]
    wanted = ("native","simple_refit","native_neural","history_neural","source_lead_blend","published_fforma6",
              "conditioned","clock_only","motion_fingerprint","within_medium_shuffle",
              "source_measured","source_mixed","source_numerical")
    pairs += [(candidate,b) for b in (*arms[1:],*wanted) if b in set(data.arm)]
    if kind=="risk":
        pairs.append(("clock_only_fractional","clock_only"))
    postfix = "_"+"_".join(map(str,seeds)) if kind=="experts" and len(seeds)>1 else ""
    out = ROOT/f"score_{kind}{postfix}"
    out.mkdir(exist_ok=True)
    summary = fit_scores(data,pairs,[240,480])
    summary.to_csv(out/"paired.csv",index=False)
    original = phases(data)
    original.to_csv(out/"file_scores.csv",index=False)
    original.groupby(["scope","arm","rate","checkpoint"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    if len(seeds)>1:
        for seed,frame in zip(seeds,current):
            individual = pd.concat((frame,overhead),ignore_index=True)
            fit_scores(individual,pairs,[480]).to_csv(out/f"seed_{seed}.csv",index=False)
    sign = pd.concat([checked(p,"signed_utility.csv.gz") for p in paths],ignore_index=True)
    keys = ["scope","rate","arm","region"]
    cols = ["reference_mse","twice_alignment","energy","updated_mse"]
    sign.groupby([*keys,"file"])[cols].mean().groupby(level=[0,1,2,3]).mean().to_csv(out/"signed_utility.csv")
    if kind=="experts":
        gates = pd.concat([checked(p,"gate_values.csv.gz") for p in paths],ignore_index=True)
        lead = [f"lead_{j}" for j in range(1,21)]
        gates.groupby(["scope","rate","arm","file"])[lead].mean().groupby(level=[0,1,2]).mean().to_csv(
            out/"gate_by_scope.csv")
    curves(data,out,480,{"native","frozen",*arms})
    save_receipt(out,"receipt.json",code=sha_file(Path(__file__)),
                 sources={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json")
                          for p in (fixed,baseline,*paths,*parents)},new_native_denoises=0,new_confirmation_opened=0)
    focus = summary.query("view=='full' and rate==0 and metric=='mse' and checkpoint==480")
    print(focus[["scope","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family",choices=tuple(FAMILIES))
    cli.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    a = cli.parse_args()
    run(a.family,a.seeds)
