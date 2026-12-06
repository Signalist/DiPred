"""Conditional local error dynamics estimated from verified four-frame hindcasts."""

import hashlib

import numpy as np
import torch


CUTS = (8, 12, 16)
LIMIT = .95
ARMS = ("ordered", "mispaired", "isotropic", "motion", "current")


def tiles(field):
    if field.ndim != 5 or field.shape[1] != 2 or field.shape[-2:] != (32, 64):
        raise ValueError("expected a physical velocity tensor [N,2,T,32,64]")
    n,_,t,_,_ = field.shape
    return field.reshape(n,2,t,4,8,4,16).permute(0,3,5,2,4,6,1).reshape(n,4,4,t,128,2)


def untile(field):
    n,_,_,t,_,_ = field.shape
    return field.reshape(n,4,4,t,8,16,2).permute(0,6,3,1,4,2,5).reshape(n,2,t,32,64)


def relative_steps(field,last):
    return field - torch.cat((last,field[:,:,:-1]),dim=2)


def issued_support(x,helper,cuts):
    forecast, motion, error = [], [], []
    for cut in cuts:
        prefix = x[:,:,:cut].contiguous()
        predicted,_ = helper.forecasts(prefix)
        known = x[:,:,cut:cut+4]
        last = prefix[:,:,-1:]
        forecast.append(tiles(relative_steps(predicted,last)))
        motion.append(tiles(relative_steps(known,last)))
        error.append(tiles(known-predicted))
    return tuple(torch.stack(parts,dim=3) for parts in (forecast,motion,error))


def offsets(x,blocks):
    stripe = x[:,:,::4,::8,::16].contiguous().cpu().numpy()
    check = np.stack([np.frombuffer(hashlib.sha256(v.tobytes()).digest(),dtype=np.uint8)[:blocks]
                      for v in stripe]).astype(np.int64)
    return torch.as_tensor(check%2+1,device=x.device)


def gram(x):
    return x.transpose(-1,-2)@x


def regularized(a, strength):
    eye = torch.eye(a.shape[-1],device=a.device,dtype=a.dtype)
    return a + strength*a.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-12)[...,None,None]*eye


def conditioned(issued,residual):
    """Remove the same issued first-difference drivers from both residual states."""
    tile_size = residual.shape[3:6]
    older = residual[:,:,:,:,:-1].flatten(3,5).double()
    newer = residual[:,:,:,:,1:].flatten(3,5).double()
    force = torch.cat((issued[:,:,:,:,:-1],issued[:,:,:,:,1:]),dim=-1).flatten(3,5).double()
    fac = regularized(gram(force), .08)
    response = torch.cat((older,newer),dim=-1)
    weights = torch.linalg.solve(fac, force.transpose(-1,-2)@response)
    left,right = (response-force@weights).split(2,dim=-1)
    b,_,pixels = tile_size
    return left.unflatten(3,(b,3,pixels)),right.unflatten(3,(b,3,pixels))


def bound(a):
    op_norm = torch.linalg.matrix_norm(a,ord=2,dim=(-2,-1)).clamp_min(1.e-12)
    return a*(LIMIT/op_norm).clamp(max=1)[...,None,None]


def operators(issued,motion,error,phase_shift,verify=False):
    older,newer = conditioned(issued,error)
    order = (torch.arange(3,device=issued.device)[None,None]+phase_shift[...,None])%3
    shuffled = newer.gather(4,order[:,None,None,:,:,None,None].expand_as(newer))
    older = older.flatten(3,5)
    a = regularized(gram(older),.12)
    old = older.transpose(-1,-2)
    cross = old@newer.flatten(3,5)
    full = torch.linalg.solve(a,cross)
    moved = torch.linalg.solve(a,old@shuffled.flatten(3,5))
    tile_damping = cross.diagonal(dim1=-2,dim2=-1).sum(-1)/a.diagonal(dim1=-2,dim2=-1).sum(-1)
    isotropic = tile_damping[...,None,None]*torch.eye(2,device=a.device,dtype=a.dtype)
    m0,m1 = conditioned(issued,motion)
    m0 = m0.flatten(3,5)
    motion_map = torch.linalg.solve(regularized(gram(m0),.12),m0.transpose(-1,-2)@m1.flatten(3,5))
    if verify:
        assert not (order==torch.arange(3,device=a.device)).any()
        assert torch.equal(newer.sort(4).values,shuffled.sort(4).values)
        assert torch.allclose(gram(newer.flatten(3,5)),gram(shuffled.flatten(3,5)),atol=1e-9,rtol=3e-7)
    maps = dict(ordered=full,mispaired=moved,isotropic=isotropic,motion=motion_map)
    return {k:bound(v).float() for k,v in maps.items()}


def rolling_features(driver,a):
    """Rotate the previous predicted state; the current driver is known at issue."""
    if a is None:
        return driver
    state = torch.zeros_like(driver[:,:,:,0])
    result = []
    for t in range(driver.shape[3]):
        propagated = state @ a.unsqueeze(-3)
        state = propagated + driver[:,:,:,t]
        result.append(state)
    return torch.stack(result,dim=3)


def freeze_inputs(mode,x,h,c,b,helper,verify=False):
    if mode == "observed":
        prefix = x[:,:,:16].contiguous()
        c,predictors = helper.forecasts(prefix)
        h,b = predictors.unbind(dim=2)
        known = prefix
        cuts = CUTS[:2]
    else:
        known = x
        cuts = CUTS
        if mode == "strong_history":
            h,c = c,h
    issued,motion,error = issued_support(known,helper,cuts)
    a = operators(issued,motion,error,offsets(known,len(cuts)),verify=verify)
    last = known[:,:,-1:]
    d0,d1,d2 = (tiles(relative_steps(u,last)) for u in (c,h,b))
    v0,v1,v2 = (tiles(u-last) for u in (c,h,b))
    drift = tiles(last-known[:,:,-5:-4]).expand_as(v0)
    direct = torch.stack((v0,v1-v0,v2-v0,d0,d1,d2,drift),dim=-2)
    driving = torch.stack((d0,d1-d0,d2-d0),dim=-2)
    return direct,driving,a,c


def design(direct,driver,a,previous=None):
    v = torch.cat((direct,rolling_features(driver,a)),dim=-2)
    if previous is not None:
        state = previous if a is None else (previous@a.unsqueeze(-3))
        v = torch.cat((v,previous.unsqueeze(-2),state.unsqueeze(-2)),dim=-2)
    t = torch.linspace(.05,1,v.shape[3],device=v.device,dtype=v.dtype).view(1,1,1,-1,1,1,1)
    units = driver.square().mean((3,4,5,6)).clamp_min(4e-12).sqrt().log().clamp(-12,2)
    features = [v, v*(2*t-1), v*(6*t.square()-6*t+1), v*units[:,:,:,None,None,None,None]]
    return torch.cat(features,dim=-2).transpose(-1,-2)


def previous_errors(e):
    previous = e[:,:, :-1]
    return tiles(torch.cat((torch.zeros_like(e[:,:,:1]),previous),dim=2))
