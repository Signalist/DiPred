"""Issue a single 20-to-20 physical forecast from a tensor of observed velocity."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from context_data import SEEDS, SIGNED
from cross_members import CORNERS, OUT
from dense_hindcast import support_error
from episode_data import Support
from fit_dynamic import setup
from fit_members import HERE, STATE
from fit_regime_coverage import load_source_model
from history_basis import XOnlyCenter
from kinematics_data import physical
from phase_regime_data import descriptors
from prepare_members import issue
from phase_corrector import predict
from revision_data import ReferenceIssue
from strict_motion import motion_only


@torch.inference_mode()
def infer(x,rate,seed,arm):
    if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or len(x)==0 or not x.isfinite().all():
        raise ValueError("Expected nonempty finite physical velocity of shape [N,2,20,32,64].")
    x = x.float().cuda().contiguous()
    short = Support()
    model_path = (HERE/f"fits_{seed}"/"expanded_full"/arm if arm in STATE else OUT/str(seed)/arm)
    forecaster = XOnlyCenter() if arm=="history_only" else ReferenceIssue()
    torch.cuda.synchronize()
    start = perf_counter()
    if arm=="history_only":
        history = physical(forecaster(x)[0])
        e = support_error(x,short)
        inputs = descriptors(x,history,history,history,e,np.full(len(x),rate))
        calls = 0
    else:
        fields,calls = issue(x,forecaster,short)
        fields["x"] = x
        if arm in STATE:
            inputs = motion_only(fields,pd.DataFrame({"rate":np.full(len(x),rate)}),"ordinary_ridge")
        else:
            anchor,query = CORNERS[arm]
            b,n,h,e = (fields[k].cuda() for k in (anchor,query,"strict_history","error"))
            inputs = descriptors(x,b,n,h,e,np.full(len(x),rate))
    torch.cuda.synchronize()
    feature_seconds = perf_counter()-start
    model = load_source_model(model_path,inputs.shared.shape[1],480)
    torch.cuda.synchronize()
    start = perf_counter()
    point = predict(model,inputs,arm if arm in STATE else SIGNED)
    torch.cuda.synchronize()
    head_seconds = perf_counter()-start
    assert point.shape==x.shape and point.isfinite().all()
    return dict(prediction=point.cpu(),anchor=inputs.anchor.cpu(),native_denoises=calls,
                point_issue_seconds=feature_seconds+head_seconds,head_seconds=head_seconds,arm=arm,seed=seed,rate=rate)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,help="A torch tensor of physical [N,2,20,32,64] observed velocities")
    p.add_argument("output",type=Path,help="A new .pt file for the forecast and execution receipt")
    p.add_argument("--rate",type=int,choices=(1,2),default=1)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--arm",choices=(*STATE,*CORNERS),default=SIGNED)
    a = p.parse_args()
    setup()
    assert not a.output.exists(),a.output
    result = infer(torch.load(a.observed,weights_only=True,map_location="cpu"),a.rate,a.seed,a.arm)
    with a.output.open("xb") as f:
        torch.save(result,f)
    print({k:v for k,v in result.items() if not torch.is_tensor(v)})
