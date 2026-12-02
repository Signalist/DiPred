"""Estimate the in-plane motion of velocity fluctuations from observed frames."""
import torch
import torch.nn.functional as F


def derivative(v):
    shape=v.shape
    a=F.pad(v.reshape(-1,1,*shape[-2:]),(1,1,1,1),mode="replicate")
    return (.5*(a[:,:,1:-1,2:]-a[:,:,1:-1,:-2])).reshape(shape),(.5*(a[:,:,2:,1:-1]-a[:,:,:-2,1:-1])).reshape(shape)


def fit_motion(x,grid,scale,unordered=False):
    mean=x.mean(2)
    history=x-mean[:,:,None]
    if unordered:
        history=history.sort(2).values
    # Pixel units with the positive row axis downward. Initialize at the
    # physical mean velocity projected onto the two measurement-plane axes.
    prior=mean.clone()*scale
    prior[:,1]=-prior[:,1]
    flow=prior.clone()
    past=history[:,:,:-1].flatten(1,2)
    future=history[:,:,1:].flatten(1,2)
    dx,dy=derivative(past)
    combined=torch.cat([past,dx,dy],1)
    unit=flow.new_tensor([2/63,2/31])[None,:,None,None]
    def smooth(v):return F.avg_pool2d(v,7,stride=1,padding=3,count_include_pad=False)
    for _ in range(2):
        pos=grid[None]-(flow*unit).permute(0,2,3,1)
        adv,gx,gy=F.grid_sample(combined,pos,padding_mode="border",align_corners=True).chunk(3,1)
        res=adv-future
        a,b,d,rx,ry=smooth(torch.stack([(gx*gx).mean(1),(gx*gy).mean(1),(gy*gy).mean(1),
                                        (gx*res).mean(1),(gy*res).mean(1)],1)).unbind(1)
        prior_weight=.12*(a+d)+.0003*x.square().mean((1,2,3,4))[:,None,None]
        a=a+prior_weight
        d=d+prior_weight
        rx=rx+prior_weight*(prior[:,0]-flow[:,0])
        ry=ry+prior_weight*(prior[:,1]-flow[:,1])
        det=(a*d-b*b).clamp_min(1e-20)
        update=torch.stack([(d*rx-b*ry)/det,(a*ry-b*rx)/det],1)
        flow=(flow+update.clamp(-1,1)).clamp(-4,4)
    return flow


def trace_grids(flow,grid):
    norm=flow.new_tensor([2/63,2/31])[None,:,None,None]
    flow=flow*norm
    pos=grid[None].expand(len(flow),-1,-1,-1)
    result={}
    valid=torch.ones_like(pos[...,0],dtype=torch.bool)
    for j in range(1,9):
        u=F.grid_sample(flow,pos,align_corners=True,padding_mode='border')
        pos=pos-u.permute(0,2,3,1)
        valid=valid&(pos.abs().amax(-1)<=1)
        if j in (1,4,8):
            result[j]=(pos,valid[:,None])
    return result
