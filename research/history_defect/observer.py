"""Infer a local one-step velocity increment model from the issued history."""
import torch
from torch.nn import functional as F

TILE=8


def tokens(x):
    n,c,t,h,w=x.shape
    return x.reshape(n,c,t,h//TILE,TILE,w//TILE,TILE).permute(0,3,5,2,4,6,1).reshape(n,h//TILE,w//TILE,t,TILE*TILE,c)


def untile(z):
    n,h,w,t,s,c=z.shape
    return z.reshape(n,h,w,t,TILE,TILE,c).permute(0,6,3,1,4,2,5).reshape(n,c,t,h*TILE,w*TILE)


def regressors(previous,current):
    dy,dx=torch.gradient(current,dim=(-2,-1))
    flat=current.flatten(0,2)[:,None]
    padded=F.pad(flat,(1,1,1,1),mode="replicate")
    lap=(padded[:,:,2:,1:-1]+padded[:,:,:-2,1:-1]+padded[:,:,1:-1,2:]+padded[:,:,1:-1,:-2]-4*flat)
    return tokens(torch.cat((current-previous,dy,dx,lap.reshape_as(current),torch.ones_like(current[:,:1])),1))


def infer(h,mode="matched"):
    # Per-patch fit to observed transitions only. Independent affine offset is regularized too.
    x=regressors(h[:,:,:-2],h[:,:,1:-1]).flatten(3,4)
    target=tokens(h[:,:,2:]-h[:,:,1:-1])
    if mode=="mispaired":
        target=target.roll(target.shape[3]//2,3)
    target=target.flatten(3,4)
    scale=x.square().mean(-2,keepdim=True).sqrt().clamp_min(1e-6)
    u=x/scale
    a=u.transpose(-1,-2)@u/x.size(-2)
    b=u.transpose(-1,-2)@target/x.size(-2)
    w=torch.linalg.solve(a+.1*torch.eye(a.shape[-1],device=a.device,dtype=a.dtype),b)/scale.squeeze(-2).unsqueeze(-1)
    return w


def defects(h,b,mode="matched"):
    w=infer(h,mode)
    if mode=="spatial-swap":
        w=w.roll(w.shape[2]//2,2)
    span=torch.cat((h[:,:,-2:],b),2)
    x=regressors(span[:,:,:-2],span[:,:,1:-1])
    inc=untile(x@w.unsqueeze(3))
    return inc-(span[:,:,2:]-span[:,:,1:-1])
