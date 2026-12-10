"""Apply a trained prefix corrector to an already issued, frozen strong forecast."""

import argparse
from pathlib import Path

import numpy as np
import torch

from fit_prefix_adaptation import PrefixCorrection, inputs, predict


def run(source,weights,target,device,mode):
    with np.load(source,allow_pickle=False) as data:
        obs,point,rate = (torch.as_tensor(data[name],dtype=torch.float32,device=device)
                          for name in ("history","frozen_blend","rate"))
    if obs.ndim!=5 or obs.shape[1:3]!=(2,20) or obs.shape!=point.shape:
        raise ValueError("Expected history and frozen_blend with identical N × 2 × 20 × H × W shapes.")
    if rate.shape!=(len(obs),) or not torch.isin(rate,rate.new_tensor([1,2])).all():
        raise ValueError("Expected one rate code (1 for 0.02 s or 2 for 0.04 s) per sample.")
    if min(obs.shape[0],*obs.shape[-2:])<1 or any(size%4 for size in obs.shape[-2:]):
        raise ValueError("Expected a nonempty batch and spatial dimensions divisible by four.")
    if not torch.isfinite(obs).all() or not torch.isfinite(point).all():
        raise ValueError("Input velocity must be finite.")
    model = PrefixCorrection().to(device).eval()
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    fields = inputs(obs,point,rate)
    prediction = predict(model,fields[mode],point)
    with target.open("wb") as stream:
        np.save(stream,prediction.cpu().numpy(),allow_pickle=False)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path,help="NPZ with history, frozen_blend and rate in physical units")
    cli.add_argument("weights",type=Path)
    cli.add_argument("target",type=Path,help="Corrected velocity NPY")
    cli.add_argument("--mode",choices=("issued_context","direct_history"),default="issued_context")
    cli.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    run(args.source,args.weights,args.target,args.device,args.mode)
