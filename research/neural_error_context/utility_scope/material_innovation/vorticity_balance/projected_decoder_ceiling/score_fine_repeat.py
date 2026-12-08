"""Compare fine-query seed replication and matched budget extension."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_residual_coordinates import DEPENDENCY
from physical_scores import fit_scores
from repeat_fine_query import ARMS, ROOT, SHELF
from score_components import checked
from score_decoder import fit_table
from score_direction_readout import NAMES, curves
from score_medium import METRICS, phases
from score_window import assert_common


def paired_reproduction(seed42, again):
    keys = ["scope","file","boundary","group","rate","arm","checkpoint","lead"]
    both = [
        p[p.arm.isin(ARMS) & p.checkpoint.isin((240,480))].groupby(keys).mse.mean().sort_index()
        for p in (seed42, again)
    ]
    pd.testing.assert_index_equal(both[0].index, both[1].index)
    difference = (both[0]-both[1]).abs()
    assert np.isfinite(difference.to_numpy()).all()
    return pd.DataFrame(dict(original_mse=both[0], replay_mse=both[1], abs_delta=difference))


def run(kind):
    initial, pairs, _, parents = fit_table()
    extra = ROOT.parent/"observed_residual_coordinates"/"calibration_controls"/"fit"
    calibration = checked(extra,"physical_leads.csv.gz")
    calibration = calibration[calibration.arm.isin(("calibrated_observed","calibrated_shifted"))]
    joint = checked(DEPENDENCY,"physical_leads.csv.gz")
    joint = joint[joint.arm.eq("joint_signed")].assign(checkpoint=0)
    controls = pd.concat((calibration,joint),ignore_index=True)
    extra_arms = ("calibrated_observed","calibrated_shifted","joint_signed")
    pairs += [("fine_actual", k) for k in extra_arms]
    pairs += [("inverse_span","frozen"), ("fine_coarse_native","fine_interpolated")]
    out = ROOT/f"score_{kind}"
    out.mkdir(exist_ok=True,parents=True)
    if kind == "repeat":
        sources = [SHELF/f"{seed}_480" for seed in (7,109)]
        repeats = [checked(path,"physical_leads.csv.gz") for path in sources]
        data = pd.concat((initial,controls,*repeats),ignore_index=True)
        steps = [240,480]
        fixed = pd.concat((initial[initial.checkpoint.eq(0)&~initial.arm.eq("frozen")],controls),ignore_index=True)
        for seed, inputs in zip((42,7,109), (initial,*repeats)):
            raw = inputs[inputs.arm.isin(("frozen",*ARMS))]
            part = pd.concat((fixed,raw),ignore_index=True)
            fit_scores(part,pairs,[480]).to_csv(out/f"seed_{seed}.csv",index=False)
        NAMES.update(frozen="Frozen inverse MSE", fine_interpolated="Fine grid with coarse features",
                     fine_actual="Fine grid with fine features", fine_coarse_native="Fine grid with coarse Native")
        curves(data,out,480,{"native","frozen",*ARMS})
    else:
        sources = [SHELF/"42_960"]
        longer = checked(sources[0],"physical_leads.csv.gz")
        parity = paired_reproduction(initial, longer)
        parity.reset_index().groupby(["scope","arm","checkpoint"]).abs_delta.agg(["max","mean"]).to_csv(
            out/"seed42_reproduction.csv")
        fixed = initial[initial.checkpoint.eq(0)&~initial.arm.eq("frozen")]
        data = pd.concat((longer,fixed,controls),ignore_index=True)
        steps = [240,480,960]
    assert_common(data)
    table = fit_scores(data,pairs,steps)
    table.to_csv(out/"paired.csv",index=False)
    details = phases(data)
    details.to_csv(out/"file_scores.csv",index=False)
    details.groupby(["scope","arm","rate","checkpoint"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    save_receipt(out,"receipt.json",code=sha_file(Path(__file__)),
                 sources={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json")
                          for p in (*parents,*sources,extra)}, new_native_denoises=0,new_confirmation_opened=0)
    show = table.query("scope=='measured_original' and view=='full' and metric=='mse' and rate==0 and arm=='fine_actual'")
    print(show[["checkpoint","reference","effect_pct","group_lo","group_hi"]].round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind",choices=("repeat","budget"))
    run(cli.parse_args().kind)
