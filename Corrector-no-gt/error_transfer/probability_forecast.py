"""Apply a frozen signed transport kernel to a single native DiPred rollout."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .stacked_transport import Stacked


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--horizon",type=int,default=200)
    p.add_argument("--noise-seed",type=int)
    p.add_argument("--method",choices=("diffusion","measured","phase"),default="diffusion")
    args=p.parse_args()
    x=np.load(args.prefix,allow_pickle=False)
    if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not len(x) or not np.issubdtype(x.dtype,np.floating) or not np.isfinite(x).all():
        p.error("expected finite physical velocities [batch,2,20,32,64]")
    if args.prefix.resolve()==args.output.resolve():p.error("output must differ from the input")
    if args.horizon%20 or not 20<=args.horizon<=960:p.error("horizon must be a multiple of 20 up to 960")
    if args.method=="phase":
        from .phase_increment_state import PhaseForecast
        model=PhaseForecast()
    else:model=Stacked("paired" if args.method=="diffusion" else "empirical",trained=False)
    y=model.forecast(torch.as_tensor(x,device="cuda",dtype=torch.float32),args.horizon,noise=args.noise_seed)
    if not torch.isfinite(y).all():raise FloatingPointError("nonfinite forecast")
    with args.output.open("wb") as out:np.save(out,y.cpu().numpy(),allow_pickle=False)


if __name__=="__main__":main()
