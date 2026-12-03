"""Run the gated coefficient recurrence with one native trajectory per release."""
import argparse
from pathlib import Path

import numpy as np
import torch

from flow import CHECKPOINT,Native,sha
from .gated_patch_state import GatedPatchState
from .patch_coefficient_forecast import Forecast as PatchForecast
from .train_gated_patch import paths


class Forecast(PatchForecast):
    def __init__(self,seed=42,weights=None,unbounded=False):
        expected="spatial"
        if unbounded:
            from .unbounded_patch_state import UnboundedPatchState,paths as unbounded_paths
            expected="free_spatial"
            model=UnboundedPatchState
            default=unbounded_paths(expected,seed)[0]
        else:
            model=GatedPatchState
            default=paths(expected,seed)[0]
        path=Path(weights) if weights is not None else default
        checkpoint=torch.load(path,map_location="cpu")
        if checkpoint["config"]["arm"]!=expected or checkpoint["config"]["backbone"]!=sha(CHECKPOINT):
            raise ValueError("Expected gated spatial state weights for the frozen DiPred predictor")
        self.model=model(expected).cuda().eval().requires_grad_(False)
        self.model.load_state_dict(checkpoint["model"])
        self.native=Native()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",type=int,choices=(42,7),default=42)
    parser.add_argument("--horizon",type=int,default=200)
    parser.add_argument("--unbounded",action="store_true")
    args=parser.parse_args()
    observed=np.load(args.prefix,allow_pickle=False)
    single=observed.ndim==4
    if single:
        observed=observed[None]
    forecast=Forecast(args.seed,unbounded=args.unbounded)
    result=forecast(torch.as_tensor(observed,device="cuda",dtype=torch.float32),args.horizon)
    with args.output.open("wb") as handle:
        np.save(handle,(result[0] if single else result).cpu().numpy(),allow_pickle=False)
