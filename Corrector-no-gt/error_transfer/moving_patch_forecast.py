"""Release a single-trajectory forecast from the frozen moving-coefficient weights."""
import argparse
from pathlib import Path

import numpy as np
import torch

from flow import CHECKPOINT, Native, sha
from .moving_patch_state import MovingPatchState, paths
from .patch_coefficient_forecast import Forecast as FixedChartForecast
from .source_patch_chart import SOURCE_ASSET


class Forecast(FixedChartForecast):
    def __init__(self,seed=42,weights=None):
        path=Path(weights) if weights is not None else paths("propagate",seed)[0]
        checkpoint=torch.load(path,map_location="cpu")
        if checkpoint["config"]["arm"]!="propagate" or checkpoint["config"]["backbone"]!=sha(CHECKPOINT):
            raise ValueError("Expected moving residual coefficients for the native DiPred checkpoint")
        self.model=MovingPatchState("propagate").cuda().eval().requires_grad_(False)
        self.model.load_state_dict(checkpoint["model"])
        if bytes(self.model.asset_digest.cpu().tolist()).hex()!=sha(SOURCE_ASSET):
            raise ValueError("The checkpoint and source basis revisions differ")
        self.native=Native()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",choices=(42,7),type=int,default=42)
    parser.add_argument("--horizon",type=int,default=200)
    args=parser.parse_args()
    prefix=np.load(args.prefix,allow_pickle=False)
    single=prefix.ndim==4
    if single:
        prefix=prefix[None]
    forecast=Forecast(args.seed)
    prediction=forecast(torch.as_tensor(prefix,device="cuda",dtype=torch.float32),args.horizon)
    with args.output.open("wb") as handle:
        np.save(handle,prediction[0].cpu().numpy() if single else prediction.cpu().numpy(),allow_pickle=False)
