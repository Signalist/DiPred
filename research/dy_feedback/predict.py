"""Issue a 20-frame forecast using the pre-assessment validation decision."""
import argparse
from pathlib import Path

import torch

from ..dy_residual.train import residual
from ..structured_residual.core import Native
from .common import OUT, SEEDS, read_json, setup
from .score import model_for


@torch.no_grad()
def issue(history,seed):
    if history.ndim!=5 or history.shape[1:]!=(2,20,32,64):
        raise ValueError('Expected physical velocities [batch,2,20,32,64]')
    method=read_json(OUT/'lock.json')['deploy']
    base=Native()(history)
    if method=='Backbone':
        return base
    model,mean,scale,schedule=model_for(method,seed)
    return base+residual(model,(history-mean)/scale,(base-mean)/scale,schedule)*scale


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--seed',default=42,type=int,choices=SEEDS)
    args=parser.parse_args()
    setup()
    torch.save(issue(torch.load(args.input,map_location='cuda').float(),args.seed).cpu(),args.output)
