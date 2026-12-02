"""Bilinear displacement in grid pixels with replicated border values."""
import torch


def warp(field,shift):
    n,c,t,ny,nx=field.shape
    # Differentiate explicit pixel bilinear weights. On the installed CUDA
    # build, the grid_sample/grid-gradient combination failed a finite difference.
    yy,xx=torch.meshgrid(torch.arange(ny,device=field.device),torch.arange(nx,device=field.device),indexing="ij")
    px=(xx+shift[:,0]).clamp(0,nx-1)
    py=(yy+shift[:,1]).clamp(0,ny-1)
    x0,y0=px.floor().long(),py.floor().long()
    x1,y1=(x0+1).clamp_max(nx-1),(y0+1).clamp_max(ny-1)
    wx,wy=(px-x0)[:,None],(py-y0)[:,None]
    flat=field.flatten(-2)
    def sample(x,y):
        ids=(y*nx+x).flatten(-2)[:,None].expand(-1,c,-1,-1)
        return flat.gather(-1,ids).reshape(n,c,t,ny,nx)
    a=torch.lerp(sample(x0,y0),sample(x1,y0),wx)
    b=torch.lerp(sample(x0,y1),sample(x1,y1),wx)
    return torch.lerp(a,b,wy)
