"""Shared physical panels and the one-call deterministic denoising tape."""
from pathlib import Path
import numpy as np
import torch
from research.temporal_residual.data import ROOT, Native, OUT as PREVIOUS, panel, read, write, sha
from research.temporal_residual.evaluation import Forecast

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
CACHE=ROOT/".cache/observable_dynamics"
WEIGHTS=OUT/"models"
for folder in (OUT,CACHE,WEIGHTS): folder.mkdir(parents=True,exist_ok=True)
SEEDS=(42,7,109)


def tape(native,h):
    clean=[]
    hook=native.predictor.net.register_forward_hook(lambda layer,args,out:clean.append(out))
    try:
        b=native(h.contiguous())
    finally:
        hook.remove()
    assert len(clean)==4
    return b,(clean[0]-clean[-1])*native.std,(clean[2]-clean[-1])*native.std


def power(x):
    return x.double().square().mean(tuple(range(1,x.ndim)))


def oracle_basis(h,rank):
    z=(h-h.mean(2,keepdim=True)).transpose(1,2).flatten(2).double()
    # Left singular vectors from the small time Gram; no labels.
    eig,v=torch.linalg.eigh(z@z.mT)
    return ((v[:,:,-rank:].mT@z)/eig[:,-rank:,None].clamp_min(1e-14).sqrt())


def project(z,basis):
    f=z.transpose(1,2).flatten(2).double()
    return ((f@basis.mT)@basis).view(len(z),20,2,32,64).transpose(1,2).to(z.dtype)
