"""Learn lead- and component-specific coefficients from trajectory-weighted field MSE."""
import torch
from torch.nn import functional as F

def patch(v):
    shape=v.shape
    a=F.avg_pool2d(v.reshape(-1,1,*shape[-2:]),8,8)
    return a.repeat_interleave(8,-2).repeat_interleave(8,-1).reshape(shape)

def log_ratio(a,b):
    return ((a+1e-10)/(b+1e-10)).log().clamp(-5,5)/5

def design(x,history,ref,support,arm):
    delta=ref-history
    activity=(x-x.mean(2,keepdim=True)).square().mean(2,keepdim=True)
    energy=patch(activity)
    velocity=patch(x.diff(dim=2).square().mean(2,keepdim=True))
    gap=patch(delta.square())
    tail=x[:,:,-6:]
    drift=tail.mean(2,keepdim=True)-x[:,:,-12:-6].mean(2,keepdim=True)
    slow=patch((tail-x[:,:,-12:-6]).square().mean(2,keepdim=True))
    fast=patch(x[:,:,-3:].diff(dim=2).square().mean(2,keepdim=True))
    state=[torch.ones_like(delta),log_ratio(gap,energy),log_ratio(velocity,energy),
           log_ratio(slow,energy),log_ratio(fast,velocity)]
    if arm not in ('activity','affine_mask'):
        # Per-cut relative error, normalized in physical units within the same patch.
        measured=patch(support.square().mean(4))
        state[-2:]=[log_ratio(measured[:,:,cut,0],measured[:,:,cut,1])[:,:,None] for cut in (0,1)]
    directions=[delta*s for s in state]
    if arm in ('signed','drift','history_only','affine_signed','affine_mask'):
        # Signed local center errors retain the physical field. Smoothing spans
        # neighboring sites, whereas the scalar decision summarizes an 8x8 patch.
        bias=support[:,:,:,:2].mean((2,4))
        if arm in ('drift','affine_mask'):
            bias=torch.stack([x[:,:,cut:cut+6].mean(2)-x[:,:,cut-6:cut].mean(2) for cut in (10,14)],2)
        for a in bias.unbind(2):
            local=F.avg_pool2d(F.pad(a,(2,2,2,2),mode='replicate'),5,1)
            directions.append(local[:,:,None].expand_as(delta))
    return history,torch.stack(directions,dim=-1)

def inputs(z,arm):
    x=z['x'].cuda()
    history=z['p']['history'].cuda()
    if arm=='history_only':
        ref=z['p']['anchor'].cuda()
        support=z['support'][:,:,:,[0,2]].cuda()
    else:
        ref=z['p']['ridge'].cuda()
        support=z['support'].cuda()
    center,a=design(x,history,ref,support,arm)
    if arm.startswith('affine_'):
        from models.center import affine_center
        center=affine_center(z)
    return center,a

def block_design(a):
    n,c,t,h,w,k=a.shape
    return a.reshape(n,c,4,5*h*w,k)

def fit(iteration,arm):
    gram=rhs=None
    exposure=0
    for z,w in iteration:
        base,a=inputs(z,arm)
        x=block_design(a).double()
        y=(z['y'].cuda()-base).reshape(*x.shape[:-1],1).double()
        weight=w[:,None,None,None,None].double()/x.shape[-2]
        g=(weight*(x.transpose(-1,-2)@x)).sum(0)
        d=(weight*(x.transpose(-1,-2)@y)).sum(0)
        gram=g if gram is None else gram+g
        rhs=d if rhs is None else rhs+d
        exposure+=len(w)
    k=gram.shape[-1]
    eye=torch.eye(k,device=gram.device)
    ridge=.003*gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-14)
    beta=torch.linalg.solve(gram+ridge[...,None,None]*eye,rhs).squeeze(-1)
    return dict(arm=arm,beta=beta.float().cpu(),exposure=exposure,
        condition_number=torch.linalg.cond(gram+ridge[...,None,None]*eye).cpu().tolist(),
        solve='full training set, one double-precision regularized normal equation per channel and five-lead band')

def apply(base,a,model):
    coef=model['beta'].to(a.device).repeat_interleave(5,1)
    return base+(a*coef[None,:,:,None,None,:]).sum(-1)

def forecast(z,model):
    return apply(*inputs(z,model['arm']),model)
