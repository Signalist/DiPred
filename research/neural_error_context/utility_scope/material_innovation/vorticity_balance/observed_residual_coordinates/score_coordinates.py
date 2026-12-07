"""Score complete physical leads in the same held-original protocol as the anchors."""

import argparse

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_residual_coordinates import ROOT, ARMS as COORD, STEPS, DEPENDENCY
from fit_state_transport import ROOT as TRANSPORT
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_forecast_stress import previous
from score_medium import METRICS, phases
from score_window import assert_common
from state_transport import ARMS as STATE

NAMES.update(observed_coords="Observed physical coordinates", world_coords="World coordinates",
             shifted_coords="Spatially mismatched coordinates", issued_coords="Issued disagreement coordinates",
             observed_motion="Observed motion control", observed_empty="No observed errors",
             observed_history_query="No explicit Native fields", source_inverse="Frozen inverse MSE",
             source_lead_blend="Frozen lead blend", native_neural="Native neural expert",
             history_neural="History neural expert", forward_state="Forward vector transport",
             reverse_state="Reverse vector transport", fixed_state="Zero-displacement recurrence",
             forward_proposal="One-step transported proposal", joint_signed="Conditional moments")


def prior_parity(data, previous, labels):
    keys = ["scope", "file", "boundary", "group", "rate", "lead", "arm"]
    q = data[data.arm.isin(labels)].groupby(keys).mse.mean().sort_index()
    p = previous[previous.arm.isin(labels)].set_index(keys).mse.sort_index()
    pd.testing.assert_index_equal(q.index, p.index)
    np.testing.assert_allclose(q, p, rtol=3e-5, atol=1e-8)


def summaries(folders, data, out):
    rows = pd.concat([checked(p, "signed_utility.csv.gz") for p in folders], ignore_index=True)
    dims = ["scope", "rate", "arm", "region"]
    cols = ["reference_mse", "twice_alignment", "energy", "updated_mse"]
    q = rows.groupby(dims+["file", "seed"])[cols].mean()
    q.groupby(level=[0, 1, 2, 3, 4]).mean().groupby(level=[0, 1, 2, 3]).mean().to_csv(out / "signed_utility.csv")
    dims = ["scope", "rate", "arm", "checkpoint"]
    data.groupby(dims+["file", "seed"])[list(METRICS)].mean().groupby(level=[0, 1, 2, 3, 4]).mean().groupby(
        level=[0, 1, 2, 3]
    ).mean().to_csv(out / "absolute_scores.csv")
    phases(data).to_csv(out / "file_scores.csv", index=False)


def run(kind, seeds, budget):
    if kind == "coordinates":
        paths = [ROOT / "fits" / f"{s}_{budget}" for s in seeds]
        out = ROOT / "score" / f"{'_'.join(map(str, seeds))}_{budget}"
        arms, main = COORD, "observed_coords"
        subjects = [s for s in STEPS if s <= budget]
        check = {"source_inverse", "source_lead_blend", "native", "native_neural", "history_neural"}
    else:
        assert budget == 480
        paths = [TRANSPORT / f"{s}_480" for s in seeds]
        out = TRANSPORT / "score" / f"{'_'.join(map(str, seeds))}_480"
        arms, main = STATE, "forward_state"
        subjects = [240, 480]
        check = {"source_inverse", "native", "native_neural", "history_neural"}
    data = pd.concat([checked(p, "physical_leads.csv.gz") for p in paths], ignore_index=True)
    base = checked(DEPENDENCY, "physical_leads.csv.gz")
    prior_parity(data, base, check)
    additions = {"source_lead_blend", "average"} - check
    established = base[base.arm.isin(additions | {"joint_signed"}) & base.checkpoint.isin((0, 960))]
    old, refs = previous("measured", 42)
    data = pd.concat((data, established.assign(checkpoint=0), old), ignore_index=True)
    if kind == "transport":
        path = ROOT / "fits/42_960"
        q = checked(path, "physical_leads.csv.gz").query("arm=='observed_coords' and checkpoint==480")
        data = pd.concat((data, q.assign(checkpoint=0)), ignore_index=True)
        refs.append(path)
    assert_common(data)
    fixed = ("source_inverse", "source_lead_blend", "native", "native_neural", "history_neural",
             "simple_refit", "old_signed_pair", "published_fforma6", "empirical_replayed", "published_combination",
             "joint_signed", "observed_coords", "average")
    pairs = [(a, "source_inverse") for a in arms]
    pairs.extend((main, r) for r in (*arms, *fixed) if r != main and r in set(data.arm))
    pairs = list(dict.fromkeys(pairs))
    out.mkdir(exist_ok=True, parents=True)
    q = fit_scores(data, pairs, subjects)
    q.to_csv(out / "paired.csv", index=False)
    if len(seeds) > 1:
        for k in seeds:
            look = data[data.seed.eq(k) | data.checkpoint.eq(0)]
            fit_scores(look, pairs, [budget]).to_csv(out / f"seed_{k}.csv", index=False)
    summaries(paths, data, out)
    curves(data, out, budget, {"native", "source_inverse", "source_lead_blend", "simple_refit", *arms})
    if kind == "transport":
        past = pd.concat([checked(p, "observed_motion.csv.gz") for p in paths], ignore_index=True)
        levels = ["scope", "rate", "observed_lead", "file"]
        values = ["forward", "reverse", "fixed", "observed_displacement_cells"]
        score = past.groupby(levels)[values].mean().groupby(level=[0, 1, 2]).mean()
        score["forward_reduction_pct"] = 100 * (1 - score.forward / score.fixed)
        score["reverse_reduction_pct"] = 100 * (1 - score.reverse / score.fixed)
        score.to_csv(out / "observed_transport_summary.csv")
    save_receipt(out, "receipt.json", code=sha_file(__file__), signed_arms=list(arms),
                 sources={str(p.relative_to(ROOT.parent)): sha_file(p / "receipt.json")
                          for p in (*paths, DEPENDENCY, *refs)},
                 new_native_denoises=0, new_confirmation_opened=0)
    wanted = q.query("scope=='measured_original' and rate==0 and view=='full' and metric=='mse' and checkpoint==@budget")
    print(wanted[["arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=("coordinates", "transport"))
    cli.add_argument("--seeds", nargs="+", type=int, choices=(42, 7, 109), default=[42])
    cli.add_argument("--steps", choices=STEPS, type=int, default=960)
    args = cli.parse_args()
    run(args.family, args.seeds, args.steps)
