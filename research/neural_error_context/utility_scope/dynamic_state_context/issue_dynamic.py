"""Issue a single Native forecast plus a frozen-receiver dynamic correction."""

from dynamic_corrector import ARMS, forecast, package, restore

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE
from dense_hindcast import support_error
from episode_data import Support
from fit_dynamic import HERE, setup
from fit_phase import trusted
from revision_data import ReferenceIssue


@torch.inference_mode()
def issue(observed,rate,arm,weight,reference=None,auxiliary=None):
    if observed.ndim!=5 or observed.shape[1:]!=(2,20,32,64) or not observed.isfinite().all():
        raise ValueError("Expected finite observations with shape (N, 2, 20, 32, 64).")
    if rate not in (1,2) or arm not in ARMS:
        raise ValueError("Expected a registered cadence and state arm.")
    reference = ReferenceIssue() if reference is None else reference
    auxiliary = Support() if auxiliary is None else auxiliary
    x = observed.cuda().float().contiguous()
    anchor = trusted(COVERAGE,"source_anchor_selection.csv")["anchor"]
    start = perf_counter()
    emitted = reference(x)
    if reference.denoises!=4*len(x):
        raise RuntimeError("The native denoising budget changed.")
    inputs = {"x":x,"error":support_error(x,auxiliary),"native":emitted["native"],
              "strict_history":emitted["strong_state_history"],anchor:emitted[anchor]}
    pack = package(pd.DataFrame({"rate":[rate]*len(x)}),inputs,anchor)
    trusted(weight.parent,weight.name)
    model = restore(weight,pack)
    point = forecast(model,pack,arm)
    torch.cuda.synchronize()
    return point,reference.denoises,perf_counter()-start


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--rate",type=int,choices=(1,2),default=1)
    p.add_argument("--arm",choices=ARMS,default="state4")
    p.add_argument("--weights",type=Path)
    options = p.parse_args()
    setup()
    past = torch.from_numpy(np.load(options.observations,allow_pickle=False)).float()
    if past.ndim==4:
        past = past[None]
    weight = options.weights or HERE/"fits_42_480"/options.arm/"step480.pt"
    point,n,seconds = issue(past,options.rate,options.arm,weight)
    with options.output.open("wb") as f:
        np.save(f,point.numpy(),allow_pickle=False)
    print(f"{len(point)} twenty-frame issues, {n} native steps, {seconds:.4f} seconds.")
