"""Issue an autonomous forecast from a single measured prefix using fixed source coefficients."""
import argparse
from pathlib import Path

import numpy as np
import torch

from flow import CHECKPOINT, Native, sha
from .data import ROOT
from .source_patch_chart import SOURCE_ASSET, SourceChart


class Forecast:
    def __init__(self, seed=42, weights=None):
        path = Path(weights) if weights is not None else ROOT/"weights"/f"source_patch_chart_energy_spatial_{seed}.pt"
        checkpoint = torch.load(path,map_location="cpu")
        config = checkpoint["config"]
        if config["arm"]!="energy_spatial" or config["backbone"]!=sha(CHECKPOINT):
            raise ValueError("Expected a native DiPred spatial coefficient checkpoint")
        self.model = SourceChart("energy_spatial").cuda().eval().requires_grad_(False)
        self.model.load_state_dict(checkpoint["model"])
        if bytes(self.model.asset_digest.cpu().tolist()).hex()!=sha(SOURCE_ASSET):
            raise ValueError("Source basis and trained readout revisions differ")
        self.native = Native()

    @torch.inference_mode()
    def __call__(self, prefix, horizon):
        if prefix.ndim!=5 or tuple(prefix.shape[1:])!=(2,20,32,64) or len(prefix)==0:
            raise ValueError("Expected a [batch,2,20,32,64] measured prefix")
        if not prefix.is_cuda or prefix.dtype!=torch.float32:
            raise ValueError("Expected a CUDA float32 prefix")
        if not isinstance(horizon,int) or horizon<=0 or horizon%20:
            raise ValueError("Horizon must be a positive multiple of 20")
        h=prefix.contiguous()
        outputs=[]
        for t in range(0,horizon,20):
            raw,correction,_=self.model.issue(self.native,None,h,t)
            h=(raw+correction).contiguous()
            outputs.append(h)
        return torch.cat(outputs,dim=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",type=int,choices=(42,7),default=42)
    parser.add_argument("--horizon",type=int,default=200)
    args=parser.parse_args()
    value=np.load(args.prefix,allow_pickle=False)
    one=value.ndim==4
    if one:
        value=value[None]
    model=Forecast(args.seed)
    prediction=model(torch.as_tensor(value,device="cuda",dtype=torch.float32),args.horizon).cpu().numpy()
    with args.output.open("wb") as handle:
        np.save(handle,prediction[0] if one else prediction,allow_pickle=False)
