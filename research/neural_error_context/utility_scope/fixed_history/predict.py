"""Predict the next 20 physical frames from a numpy file of the past 20 observations."""
import argparse
import numpy as np
import torch
from core import FixedHistory
from fit_state import device

def main():
    p=argparse.ArgumentParser()
    p.add_argument('history',help='float64/float32 npy with [2,20,32,64] or [N,2,20,32,64]')
    p.add_argument('output',help='npy output in the same physical units, shape N,2,20,32,64')
    p.add_argument('--seed',choices=(42,7,109),type=int,default=42)
    a=p.parse_args();device()
    x=torch.as_tensor(np.load(a.history,allow_pickle=False),dtype=torch.float32,device='cuda')
    if x.ndim==4:x=x.unsqueeze(0)
    if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not torch.isfinite(x).all():raise ValueError('Expected finite observed velocity fields of shape [N,2,20,32,64]')
    np.save(a.output,FixedHistory(a.seed)(x).cpu().numpy())
if __name__=='__main__':main()
