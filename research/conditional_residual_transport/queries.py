"""Six frozen physical functionals, with signed differences on the residual y-v."""
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
BOXES=[(0,0,5,12,20,8,16),(0,15,20,12,20,28,36),(1,15,20,8,24,40,56),
       (0,0,5,12,20,40,48),(1,15,20,12,20,28,36),(1,0,5,12,20,28,36),(0,15,20,8,24,40,56)]
def box(x,b):
    c,i,j,k,l,m,n=b
    return x[...,c,i:j,k:l,m:n]
def query(x):
    vals=[box(x,b).mean((-1,-2,-3)) for b in BOXES[:6]]
    return torch.stack([*vals[:3],vals[3]-vals[0],vals[4]-vals[5],box(x,BOXES[6]).abs().amax((-1,-2,-3))],-1)
def proxy(s):
    val=[box(s,b).square().mean((-1,-2,-3)) for b in BOXES]
    return torch.stack([*val[:3],val[3]+val[0],val[4]+val[5],val[6]],-1).sqrt()
def linear_weights(device):
    weights=torch.zeros(5,2,20,32,64,device=device)
    for row,pairs in enumerate([[(0,1)],[(1,1)],[(2,1)],[(3,1),(0,-1)],[(4,1),(5,-1)]]):
        for i,sign in pairs:
            dest=box(weights[row],BOXES[i])
            dest.fill_(sign/dest.numel())
    return weights
