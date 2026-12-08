"""Score same-target forecasts separately by the actual add-back predictor."""

import argparse

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_actual_predictors import ROOT, ALTERNATIVES, ARMS, STEPS
from fit_horizon_state import save_receipt
from fit_predictor_span import ROOT as SPAN, ARMS as SPAN_ARMS, VIEWS
from fit_residual_coordinates import DEPENDENCY
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_forecast_stress import previous
from score_medium import METRICS, phases
from score_window import assert_common

NAMES.update(
    frozen="Unchanged issued predictor", source_inverse="Frozen inverse MSE",
    pooled_free="Three issued anchors", inverse_only="Frozen inverse anchor only",
    native_expert_only="Native neural anchor only", endpoints_free="Two expert anchors",
    pooled_motion="Observed-motion control", inverse_orth="Inverse anchor with projection",
    pooled_orth="Three anchors with projection", endpoints_orth="Two anchors with projection",
    strict_history_head="Strict history-only residual", native_span="Three predictors with local projection",
    inverse_span="Inverse anchor with rank-two projection", native_pool_free="Three predictors, free output",
    native_span_motion="Observed-motion span", native_span_shift="Spatially mismatched span",
    calibrated_shifted="Previously calibrated shifted coordinates",
    calibrated_observed="Previously calibrated observed coordinates"
)


def anchor_parity(raw, standard, new, alias):
    names = ["scope","file","boundary","group","rate","lead"]
    a = raw[raw.arm.eq(new)].groupby(names).mse.mean().sort_index()
    b = standard[standard.arm.eq(alias)].groupby(names).mse.mean().sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_allclose(a,b,rtol=3e-5,atol=1e-8)


def actual_metrics(data, view, steps):
    y = data[data.checkpoint.isin((0,*steps))]
    k = ["scope","arm","rate","checkpoint"]
    rank = y.groupby(k+["file","seed"])[list(METRICS)].mean()
    return rank.groupby(level=[0,1,2,3,4]).mean().groupby(level=[0,1,2,3]).mean().reset_index().assign(view_anchor=view)


def run(family,seeds,budget):
    if family=="pool":
        roots = [ROOT/"fits"/f"{s}_{budget}" for s in seeds]
        out = ROOT/"score"/f"{'_'.join(map(str,seeds))}_{budget}"
        methods, main, views = ARMS, "pooled_free", ALTERNATIVES
        checkpoints = [k for k in STEPS if k<=budget]
    else:
        assert list(seeds)==[42] and budget==480
        roots = [SPAN/"42_480"]
        out = SPAN/"score"
        methods, main, views = SPAN_ARMS, "native_span", VIEWS
        checkpoints = [240,480]
    out.mkdir(exist_ok=True,parents=True)
    known = checked(DEPENDENCY,"physical_leads.csv.gz")
    previous_values, extras = previous("measured",42)
    draw = ROOT.parent/"observed_residual_coordinates"/"calibration_controls/fit"
    calibrated = checked(draw,"physical_leads.csv.gz")
    extras.append(draw)
    anchors = {"source_inverse":"source_inverse","native_expert":"native_neural","history_expert":"history_neural",
               "source_lead_blend":"source_lead_blend","native_backbone":"native"}
    choose = ("native","history_neural","native_neural","source_inverse","source_lead_blend","source_inverse",
              "joint_signed","source_inverse","average")
    fixed = known[known.arm.isin(choose)&known.checkpoint.isin((0,960))].assign(checkpoint=0)
    plots = {"source_inverse","native_backbone","held_direct"}
    tables, values = [], []
    for view in views:
        data = pd.concat([checked(r,f"{view}_leads.csv.gz") for r in roots],ignore_index=True)
        if view in anchors:
            anchor_parity(data,known,"frozen",anchors[view])
        if view=="source_inverse":
            d = [data,fixed,previous_values,
                 calibrated[calibrated.arm.isin(("calibrated_observed","calibrated_shifted"))]]
            if family=="pool":
                strict = pd.concat([checked(p,"history_expert_leads.csv.gz") for p in roots],ignore_index=True)
                d.append(strict[strict.arm.eq("history_only")].assign(arm="strict_history_head",checkpoint=0))
            data = pd.concat(d,ignore_index=True)
        else:
            data = pd.concat((data,fixed[fixed.arm.isin(("native","source_inverse","source_lead_blend"))]),ignore_index=True)
        assert_common(data)
        allowed = set(data.arm)
        comparisons = [(k,"frozen") for k in methods if k in allowed]
        comparisons.extend((main,k) for k in methods if k in allowed and k!=main)
        if view=="source_inverse":
            comparisons += [(main,k) for k in ("native","native_neural","history_neural","source_lead_blend","simple_refit",
                            "empirical_replayed","published_fforma6","joint_signed","calibrated_observed",
                            "calibrated_shifted","strict_history_head") if k in allowed]
            if family=="pool":
                comparisons.extend((a,b) for a,b in (("pooled_orth","inverse_orth"),("endpoints_orth","inverse_orth"),
                                                       ("endpoints_free","inverse_only"),("pooled_orth","endpoints_orth")))
        else:
            comparisons.extend((main,r) for r in ("source_inverse","source_lead_blend"))
        pairs = list(dict.fromkeys(comparisons))
        points = checkpoints if view=="source_inverse" else [budget]
        table = fit_scores(data,pairs,points).assign(view_anchor=view)
        tables.append(table)
        values.append(actual_metrics(data,view,points))
        if view in plots:
            path = out/view
            path.mkdir(exist_ok=True)
            arms = {"native","frozen","source_inverse","source_lead_blend",*methods}
            curves(data,path,budget,arms)
        if view=="source_inverse":
            phases(data).to_csv(out/"file_scores.csv",index=False)
            if len(seeds)>1:
                for seed in seeds:
                    a = data[data.seed.eq(seed) | data.checkpoint.eq(0)]
                    fit_scores(a,pairs,[budget]).to_csv(out/f"seed_{seed}.csv",index=False)
    combined = pd.concat(tables,ignore_index=True)
    combined.to_csv(out/"paired.csv",index=False)
    pd.concat(values,ignore_index=True).to_csv(out/"absolute_scores.csv",index=False)
    sig = pd.concat([checked(p,"signed_utility.csv.gz") for p in roots],ignore_index=True)
    key = ["scope","rate","arm","variant","region"]
    l = ["reference_mse","twice_alignment","energy","updated_mse"]
    sig.groupby(key+["file","seed"])[l].mean().groupby(level=[0,1,2,3,4,5]).mean().groupby(
        level=[0,1,2,3,4]).mean().to_csv(out/"signed_utility.csv")
    if family=="pool":
        change = pd.concat([checked(p,"anchor_response.csv.gz") for p in roots],ignore_index=True)
        dims = ["scope","rate","arm"]
        cols = ["cancellation","correction_displacement","issued_displacement"]
        change.groupby(dims+["file","seed"])[cols].mean().groupby(level=[0,1,2,3]).mean().groupby(
            level=[0,1,2]).mean().to_csv(out/"anchor_response.csv")
    # Hash nested plots as well as top-level tables.
    figure_data = {str(p.relative_to(out)):sha_file(p) for p in out.glob("*/*") if p.suffix in (".png",".csv")}
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 sources={str(x.relative_to(ROOT.parent)):sha_file(x/"receipt.json")
                          for x in (*roots,DEPENDENCY,*extras)},figure_products=figure_data,
                 new_native_denoises=0,new_confirmation_opened=0)
    focus = combined.query("view_anchor=='source_inverse' and scope=='measured_original' and rate==0 and view=='full' and metric=='mse' and checkpoint==@budget")
    display = ["arm","reference","effect_pct","group_lo","group_hi"]
    print(focus[display].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family",choices=("pool","span"))
    cli.add_argument("--seeds",type=int,nargs="+",choices=(7,42,109),default=[42])
    cli.add_argument("--steps",type=int,choices=STEPS,default=480)
    args = cli.parse_args()
    run(args.family,args.seeds,args.steps)
