"""Run a frozen full-trajectory DiPred forecast from 20 observed velocity fields."""
import argparse
from pathlib import Path

import torch

from flow import Native,blocks
from score import load


@torch.no_grad()
def forecast(initial,method='analogsplit',horizon=200,stride=20,seed=42):
    if initial.ndim==4:
        initial=initial.unsqueeze(0)
    if initial.shape[1:]!=(2,20,32,64) or not torch.isfinite(initial).all():
        raise ValueError('Expected finite physical velocities with shape [B,2,20,32,64].')
    if horizon<=0 or horizon%stride:
        raise ValueError('Horizon must be positive and divisible by stride.')
    if method in ('bridgeon','resordered') and (stride!=20 or horizon>400):
        raise ValueError('The fitted residual-path library covers stride 20 through lead 400.')
    native=Native()
    correct=load(method,stride,seed)
    return torch.cat([p for _,_,_,p in blocks(native,initial.float().cuda(),horizon,stride,correct)],2).cpu()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--method',choices=['native','analogsplit','resordered','bridgeon'],default='analogsplit')
    ap.add_argument('--horizon',type=int,default=200)
    ap.add_argument('--stride',type=int,choices=[5,10,20],default=20)
    ap.add_argument('--seed',type=int,default=42,help='Fit seed for the point estimator, draw seed for residual paths.')
    args=ap.parse_args()
    x=torch.load(args.input,map_location='cpu',weights_only=True)
    output=forecast(x,args.method,args.horizon,args.stride,args.seed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(output,args.output)
