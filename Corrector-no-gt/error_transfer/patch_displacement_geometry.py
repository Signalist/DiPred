"""Measure whether learned displacements align the sign and shape of adjacent residual states."""
import argparse
import json

import pandas as pd
import torch

from flow import Native, sha, CHECKPOINT
from .data import Episodes, groups
from .field_warp import warp
from .local_pulse_credit import Trajectory
from .moving_patch_state import MovingPatchState, paths
from .parent_innovation_denoising_score import gain_difference
from .patch_coefficient_state import project
from .score_patch_coefficients import as_matrix
from .train_signed_field import R, load, partitions

TAG="patch_displacement_geometry"


@torch.inference_mode()
def score(native,net,ds,cases):
    outputs=[]
    gate_maps=[]
    def record(_,inputs,output):
        gate_maps.append(output.reshape(-1,20,4,8,16).sigmoid())
    hook=net.gate.register_forward_hook(record)
    try:
        with Trajectory(native) as trace:
            for batch in groups(cases,4):
                truth=ds.load(batch,200)
                history=truth[:,:,:20].contiguous()
                for t in range(0,200,20):
                    gate_maps.clear()
                    history,raw=trace.issue(net,None,history,t)
                    assert len(gate_maps)==1
                    shift=2.*(gate_maps[0][:,1:,2:]-.5).transpose(1,2)
                    actual=truth[:,:,t+20:t+40]-raw
                    estimated=history-raw
                    power=lambda x:x.square().mean((1,2,3,4))
                    for source,field in (("actual",actual),("estimated",estimated)):
                        a=project(net.basis,as_matrix(field)).reshape(len(batch),20,4,8,16).transpose(1,2)
                        before,after=a[:,:,:-1],a[:,:,1:]
                        pairs=torch.cat((shift,-shift,shift.roll(7,2)))
                        alternatives=warp(before.repeat(3,1,1,1,1),pairs).split(len(batch))
                        stats=torch.stack((power(after-before),*[power(after-value) for value in alternatives],
                                           power(shift),power(after)),1).tolist()
                        for row,values in zip(batch,stats):
                            outputs.append(dict(file=row["file"],condition=row["re"],origin=row["start"],t=t,
                                                source=source,**dict(zip(("no_displacement","learned","reverse",
                                                                          "time_shifted","squared_displacement",
                                                                          "target_energy"),values))))
            assert trace.calls==len(cases)*40
    finally:
        hook.remove()
    return pd.DataFrame(outputs),trace.calls


def run(seeds):
    native=Native()
    _, held=partitions(Episodes("dipred","fit"))
    dev=Episodes("dipred","dev")
    for seed in seeds:
        net,ledger=load("propagate",seed,MovingPatchState,paths)
        rows,cost=[],{}
        for role,ds in (("source_selection",held),("development",dev)):
            data,cost[role]=score(native,net,ds,ds.cases(200,"dev"))
            rows.append(data.assign(role=role,seed=seed))
        frame=pd.concat(rows,ignore_index=True)
        out=[]
        for (role,source),part in frame.query("t>=20").groupby(["role","source"]):
            scores=part.groupby(["condition","file"])[["no_displacement","learned","reverse","time_shifted"]].mean()
            for control in ("no_displacement","reverse","time_shifted"):
                controls=(-scores).assign(field_energy=scores[control])
                effect=gain_difference(controls,"learned",control)
                out.append(dict(role=role,source=source,control=control,**effect))
        stem=f"{TAG}_{seed}"
        frame.to_csv(R/(stem+"_windows.csv.gz"),index=False)
        pd.DataFrame(out).to_csv(R/(stem+"_paired.csv"),index=False)
        (R/(stem+"_audit.json")).write_text(json.dumps(dict(seed=seed,model=ledger["weight"],calls=cost,
                                                           backbone=sha(CHECKPOINT)),indent=2)+"\n")
        print(seed,pd.DataFrame(out).round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=(42,7))
    run(parser.parse_args().seeds)
