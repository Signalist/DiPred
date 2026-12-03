"""Interleave simple, moving, and gated predictors on identical single-record inputs."""
import argparse

import pandas as pd
import torch

from flow import Native,fields,records
from .conditional_window_score import timing_rows
from .moving_patch_state import MovingPatchState,paths as moving_paths
from .train_gated_patch import TAG,load as gated,paths as gated_paths
from .train_signed_field import R,load,paths as simple_paths


@torch.inference_mode()
def run(unbounded=False,rate=False,late_release=False):
    native=Native()
    data=fields([dict(records("development")[0],start=0)],0,20).contiguous()
    table=[]
    for seed in (42,7):
        spatial,spatial_meta=gated("spatial",seed)
        wide,wide_meta=gated("wide_simple",seed)
        moving,moving_meta=load("propagate",seed,MovingPatchState,moving_paths)
        simple,simple_meta=load("simple",seed)
        arms=dict(spatial=(spatial,spatial_meta["weight"],gated_paths("spatial",seed)[0].stat().st_size),
                  wide_simple=(wide,wide_meta["weight"],gated_paths("wide_simple",seed)[0].stat().st_size),
                  moving=(moving,moving_meta["weight"],moving_paths("propagate",seed)[0].stat().st_size),
                  simple=(simple,simple_meta["weight"],simple_paths("simple",seed)[0].stat().st_size))
        if unbounded or rate or late_release:
            from .unbounded_patch_state import UnboundedPatchState,paths as free_paths
            free,free_meta=load("free_spatial",seed,UnboundedPatchState,free_paths)
            arms["free_spatial"]=(free,free_meta["weight"],free_paths("free_spatial",seed)[0].stat().st_size)
        if rate:
            from .patch_rate_state import load_rate,paths as rate_paths
            spatial_rate,rate_meta=load_rate("rate_spatial",seed)
            arms["rate_spatial"]=(spatial_rate,rate_meta["weight"],rate_paths("rate_spatial",seed)[0].stat().st_size)
        if late_release:
            from .late_release_patch_state import load_released, paths as release_paths
            from .native_feedback_loss import load_feedback, paths as feedback_paths
            spatial_release, release_meta = load_released("spatial_released", seed)
            wide_release, wide_release_meta = load_feedback("wide_released", seed)
            arms["spatial_released"] = (spatial_release, release_meta["weight"],
                                        release_paths("spatial_released", seed)[0].stat().st_size)
            arms["wide_released"] = (wide_release, wide_release_meta["weight"],
                                     feedback_paths("wide_released", seed)[0].stat().st_size)
        table.append(timing_rows(native,seed,arms,data))
    output=pd.concat(table,ignore_index=True)
    suffix = "_plus_late_release" if late_release else ("_plus_rate" if rate else ("_plus_unbounded" if unbounded else ""))
    output.to_csv(R/(TAG+"_interleaved_runtime"+suffix+".csv"),index=False)
    print(output.groupby(["seed","arm"])[["h200_ms","extra_peak_mib"]].median().to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unbounded",action="store_true")
    parser.add_argument("--rate",action="store_true")
    parser.add_argument("--late-release",action="store_true")
    args=parser.parse_args()
    run(args.unbounded,args.rate,args.late_release)
