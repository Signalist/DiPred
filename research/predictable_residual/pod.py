"""Decouple reconstruction and prediction for a small joint-velocity patch POD."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from .physics import observable
from .probes import design, load_split, regress

SIZE = 8
SPACING = (.003421664, -.003421664, .02)


def feature_patches(history, base):
    n, _, leads, ny, nx = base.shape
    f = observable(history,base,SPACING)
    return f.reshape(n,leads,ny//SIZE,SIZE,nx//SIZE,SIZE,-1).mean((3,5))


def residual_patches(r):
    n, ch, leads, ny, nx = r.shape
    patch = r.reshape(n,ch,leads,ny//SIZE,SIZE,nx//SIZE,SIZE)
    return patch.permute(0,2,3,5,1,4,6).reshape(n,leads,ny//SIZE,nx//SIZE,-1)


def probe(cache, out):
    h,b,r,_ = load_split(cache,'fit','cpu')
    hval,bval,rval,cases = load_split(cache,'selection','cpu')
    yt = residual_patches(r).flatten(0,-2)
    yv = residual_patches(rval)
    ft = feature_patches(h,b).flatten(0,-2)
    fv = feature_patches(hval,bval)
    mean, std = ft.mean(0), ft.std(0).clamp_min(1e-6)
    xt, xv = design(ft,mean,std), design(fv,mean,std)
    bias = yt.mean(0)
    centered = yt-bias
    vectors = torch.linalg.eigh(centered.double().T@centered.double()).eigenvectors.float().flip(1)
    rows = []
    for rank in (4,8,16):
        subspace = vectors[:,:rank]
        truth = (yv-bias)@subspace
        prediction = xv @ regress(xt,centered@subspace)
        corrected = prediction@subspace.T+bias
        reconstructed = truth@subspace.T+bias
        for file in sorted({case['file'] for case in cases}):
            ids = [i for i,row in enumerate(cases) if row['file']==file]
            resid = yv[ids]
            rows.append(dict(file=file,rank=rank,native_mse=float(resid.square().mean()),
                             reconstruction_mse=float((resid-reconstructed[ids]).square().mean()),
                             latent_prediction_mse=float((truth[ids]-prediction[ids]).square().mean()),
                             correction_mse=float((resid-corrected[ids]).square().mean()),
                             coeffs=rank*xt.shape[-1]))
    pd.DataFrame(rows).to_csv(out,index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    probe(args.cache,args.out)


if __name__=='__main__':
    main()
