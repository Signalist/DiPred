"""Forecast from one observed 20-frame velocity history per sample."""
import argparse
import json
import numpy as np
import torch
from .data import OUT
from .evaluate import Forecast

def forecast(initial, horizon=200, seed=42, backbone='fno'):
    """Return CPU float32 velocity fields [batch, 2, horizon, 32, 64] in input units."""
    observed=torch.as_tensor(initial,dtype=torch.float32,device='cuda')
    if observed.ndim!=5 or tuple(observed.shape[1:])!=(2,20,32,64) or len(observed)==0:
        raise ValueError('expected [batch, 2, 20, 32, 64] velocity fields')
    if not torch.isfinite(observed).all():
        raise ValueError('velocity observations must be finite')
    if backbone=='dipred' and (observed.square().mean((1,2,3,4))==0).any():
        raise ValueError('DiPred transfer normalization requires a nonzero velocity scale')
    if horizon<20 or horizon%20:
        raise ValueError('horizon must be a positive multiple of 20')
    if backbone not in ('fno','naca_fno','dipred') or seed not in (7,42,109):
        raise ValueError('unavailable backbone or training seed')
    selected=json.loads((OUT/'freeze.json').read_text())['selected']
    system=Forecast(backbone,seed,[selected],selected)
    released,_,_=system.rollout(observed,horizon)
    return torch.cat(released[selected],dim=2)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',help='NumPy array [batch, 2, 20, 32, 64] with the observed velocity fields')
    parser.add_argument('output',help='destination .npy file for the forecast')
    parser.add_argument('--horizon',type=int,default=200)
    parser.add_argument('--seed',type=int,choices=(7,42,109),default=42)
    parser.add_argument('--backbone',choices=('fno','naca_fno','dipred'),default='fno')
    args=parser.parse_args()
    prediction=forecast(np.load(args.input,allow_pickle=False),args.horizon,args.seed,args.backbone)
    with open(args.output,'wb') as handle:np.save(handle,prediction.numpy())
