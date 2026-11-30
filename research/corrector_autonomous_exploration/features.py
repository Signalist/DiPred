"""Whole-history signed transfer and observation-conditioned delay coordinates."""
import torch
from research.corrector_residual_feedback.model import base, encode


def series(field):
    return field.transpose(1,2).flatten(2).double()


def apply_matrix(matrix, field):
    a = series(field)
    b = matrix.to(a) @ a
    return b.reshape(len(field),20,2,*field.shape[-2:]).transpose(1,2).float()


def fit_transfer(data, ids):
    # Equal weight per trajectory, centers are physical zero. Ridge is relative to
    # average history variance. All samples from a held trajectory are excluded.
    from .common import groups
    covariance = torch.zeros((20,20),dtype=torch.double,device=data.x.device)
    cross = torch.zeros_like(covariance)
    for indices in groups([data.cases[i] for i in ids]).values():
        selected = [ids[j] for j in indices]
        for chunk in torch.tensor_split(torch.tensor(selected),max(1,(len(selected)+15)//16)):
            h = series(data.x[chunk]-data.previous_p[chunk])
            r = series(data.y[chunk]-data.p[chunk])
            covariance += (h @ h.mT).sum(0)/len(indices)
            cross += (r @ h.mT).sum(0)/len(indices)
    reg = .01 * covariance.diag().mean() * torch.eye(20,device=covariance.device)
    return torch.linalg.solve(covariance+reg,cross.T).T.contiguous()


def continuation(x, order=6):
    """Predict observed velocity increments with a common delay recurrence per window.

    Estimate six scalar coefficients pooled over both components, all grid sites
    and all observable one-step shifts. Limit companion spectral radius to one
    by rescaling each coefficient according to its lag.
    """
    d = series(x).diff(dim=1)
    lag = torch.stack([d[:,order-i-1:18-i] for i in range(order)],dim=1).flatten(2)
    future = d[:,order:].flatten(1)
    cov = lag @ lag.mT
    ridge = .0001 * cov.diagonal(dim1=-2,dim2=-1).mean(1).clamp_min(1e-24)
    eye = torch.eye(order,device=x.device,dtype=d.dtype)
    a = torch.linalg.solve(cov+ridge[:,None,None]*eye,(lag @ future[:,:,None])).squeeze(-1)
    companion = eye.roll(-1,1).expand(len(x),-1,-1).clone()
    companion[:,0] = a
    radius = torch.linalg.eigvals(companion).abs().amax(1).clamp_min(1.)
    a = a/radius[:,None].pow(torch.arange(1,order+1,device=x.device))
    state = list(d[:,-order:].unbind(1))
    out = []
    for _ in range(20):
        step = sum(a[:,i,None]*state[-i-1] for i in range(order))
        state.append(step)
        out.append(step)
    delta = torch.stack(out,dim=1).cumsum(1)
    return delta.reshape(len(x),20,2,*x.shape[-2:]).transpose(1,2).float()


def inputs(x,p,h,norm,scale,matrix,arm):
    current = base(x,p,norm)
    zero = torch.zeros_like(x)
    if arm=='Local':
        return encode(current,(h,zero,zero),(1,0,0),scale)
    k = apply_matrix(matrix,h) if 'Transfer' in arm else zero
    d = x[:,:,-1:]-p+continuation(x) if 'Delay' in arm else zero
    return encode(current,(h,k,d),(1,1,1),scale)
