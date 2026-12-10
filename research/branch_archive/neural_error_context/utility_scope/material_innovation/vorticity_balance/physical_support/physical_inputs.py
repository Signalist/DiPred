"""Construct lawful, exact common-time observed support records."""
import torch
from torch.nn import functional as F

from ridge_data import SCALE
from scale_screen import feature_views

ARMS=("physical","frame","mistimed","motion","zero_native")
CUTS=(4,6)


@torch.no_grad()
def support(x,rate,helper,physical):
    assert x.shape[1:]==(2,20,32,64)
    # A batch may contain both rates, but all actions keep the same ten input slots.
    ref=x[:,:,-10:]
    if physical:
        v=torch.where(rate.view(-1,1,1,1,1)==1,x[:,:,1::2],ref).contiguous()
        dt=torch.full_like(rate,.04,dtype=x.dtype)
    else:
        v=ref.contiguous()
        dt=rate.to(x.dtype)*.02
    evidence=[]
    evolution=[]
    movement=[]
    leaves=[]
    for cut in CUTS:
        prefix=v[:,:,:cut].contiguous()
        estimate=helper.ff(prefix)[:,:,:4]
        observed=v[:,:,cut:cut+4]
        last=prefix[:,:,-1:]
        long=(last-prefix[:,:,:1]).expand_as(estimate)
        short=(last-prefix[:,:,-2:-1]).expand_as(estimate)
        planned=estimate-torch.cat((last,estimate[:,:,:-1]),2)
        e=(observed-estimate)/SCALE
        q=(observed-torch.cat((last,observed[:,:,:-1]),2))/SCALE
        q=q*(e.square().mean((1,2,3,4),keepdim=True).sqrt()/q.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1e-10))
        k=torch.cat([((f)/SCALE).asinh() for f in (estimate-last,long,short,planned)],dim=1)
        evidence.append(k)
        evolution.append(e.asinh())
        movement.append(q.asinh())
        lead=dt[:,None]*torch.arange(1,5,device=dt.device)[None]
        observed_head=dt[:,None]*torch.full((1,4),10-cut,device=dt.device)
        leaves.append(torch.stack((lead,observed_head),dim=2))
    pool=lambda a: F.avg_pool3d(torch.cat(a,dim=2),(1,2,2))
    return pool(evidence),pool(evolution),pool(movement),torch.cat(leaves,dim=1)


def choices(x,history,proxy,native,rates,helper):
    query=feature_views(x,history,proxy,native,rates)
    lawful,key,wrong,clock=support(x,rates,helper,True)
    frame,frame_key,_,frame_clock=support(x,rates,helper,False)
    mistimed=clock.clone()
    mistimed[:,:,0]=clock[:,:,0].unflatten(1,(2,4)).flip(2).flatten(1,2)
    return {
        "physical":(query["raw"],lawful,key,clock,rates),
        "frame":(query["raw"],frame,frame_key,frame_clock,rates),
        "mistimed":(query["raw"],lawful,key,mistimed,rates),
        "motion":(query["raw"],lawful,wrong,clock,rates),
        "zero_native":(query["zero_native"],lawful,key,clock,rates),
    }
