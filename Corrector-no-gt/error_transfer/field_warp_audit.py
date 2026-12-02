"""Verify physical displacement direction and derivatives for multiframe velocity fields."""
import json

import torch
import torch.nn.functional as F

from .data import ROOT
from .field_warp import warp


def audit():
    out={}
    for device in ("cpu","cuda"):
        torch.manual_seed(12)
        n,c,t,ny,nx=2,2,4,8,12
        p=torch.randn(n,c,t,ny,nx,device=device,dtype=torch.float64)
        y=torch.randn_like(p)
        z=torch.randn(n,2,3,3,4,device=device,dtype=torch.float64).mul(.07).add(.3).requires_grad_()
        keep=torch.rand(t,ny,nx,device=device)>.5
        def loss(var):
            d=F.interpolate(var,size=(t,ny,nx),mode="trilinear",align_corners=True)
            return (warp(p,d)-y).square()[:,:,keep].mean()
        g=torch.autograd.grad(loss(z),z)[0]
        direction=g/g.norm()
        analytic=(g*direction).sum()
        finite=(loss(z+1e-4*direction)-loss(z-1e-4*direction))/.0002
        torch.testing.assert_close(analytic,finite,rtol=.001,atol=1e-6)
        d=torch.zeros_like(p)
        assert torch.equal(warp(p,d),p)
        d[:,0]=1.
        assert torch.equal(warp(p,d)[...,:-1],p[...,1:])
        out[device]=dict(zero_identity=True,one_pixel_x_pullback=True,analytic_derivative=float(analytic),
                         central_difference=float(finite),absolute_difference=float((finite-analytic).abs()))
    (ROOT/"results/full_deformation_gradient.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    audit()
