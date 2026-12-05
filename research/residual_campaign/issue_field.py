"""Issue physical velocity from observed fields for endpoint and Gaussian controls."""
import argparse
import numpy as np
import torch
from common import legal
from fit_state import WEIGHTS, device, restored
from law import Law
from location import model_from
from objectives import restored as objective
from state_data import Native, UNIT, acquire, unpack
from temporal_control import Temporal
from transport import draw


@torch.inference_mode()
def issue(x,arm,model_seed,members,draw_seed):
    if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or members<1: raise ValueError('Invalid issue shape or members')
    device()
    norm=torch.load(WEIGHTS/'normalization.pt',map_location=x.device)
    b,f,_,calls=acquire(Native(),x.contiguous())
    assert calls==4*len(x)
    v=b+UNIT*unpack(restored('direct_long',42)((f-norm['mean'])/norm['scale'])[0])
    z=legal(x,b,v)
    law=Law('separable'); s=law.scale(z)
    e0=law.sample(s,members,torch.Generator(device=x.device).manual_seed(draw_seed))
    if arm in ('joint','local'):
        e=draw(objective(arm,model_seed),z,s,e0,2)
    elif arm in ('pixel','regions'):
        e=model_from(arm,model_seed)(z,s)[None]+e0
    else:
        e=Temporal().sample(arm,z,s,e0)
    return v[None]+e


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['joint','local','pixel','regions','pooled','rbf','conditional_time'])
    p.add_argument('observed');p.add_argument('output')
    p.add_argument('--model-seed',type=int,default=42)
    p.add_argument('--members',type=int,default=32)
    p.add_argument('--draw-seed',type=int,default=42)
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device='cuda',dtype=torch.float32)
    np.save(a.output,issue(x[None] if x.ndim==4 else x,a.arm,a.model_seed,a.members,a.draw_seed).cpu().numpy())
