"""Energy-matched phase tangent fields and low-cost signed coefficient probes."""

import numpy as np
import torch
from torch.nn import functional as F

RANK = 8
DIMS = (1, 3, 4)
MODES = ("aligned", "shifted", "history", "native")
ARMS = {
    "phase_signed": ("aligned", "signed"),
    "phase_unsigned": ("aligned", "unsigned"),
    "phase_mismatched": ("aligned", "mismatched"),
    "phase_lead": ("aligned", "lead"),
    "shifted_signed": ("shifted", "signed"),
    "history_signed": ("history", "signed"),
    "native_signed": ("native", "signed"),
}
DOSES = (0.03, 0.3, 3.)


def vector(x):
    return x.transpose(1, 2).flatten(2)


def field(x, like):
    return x.reshape(like.shape[0], like.shape[2], like.shape[1], *like.shape[-2:]).transpose(1, 2)


def rms(x):
    return x.square().mean(DIMS).sqrt()


def smooth_gradient(x, dim):
    """Centered inside the observed rectangular grid, one-sided at its boundary."""
    g = torch.diff(x, dim=dim)
    shift = dim % x.ndim
    first = g.narrow(dim, 0, 1)
    last = g.narrow(dim, g.shape[shift]-1, 1)
    inner = .5*(g.narrow(dim, 0, g.shape[shift]-1)+g.narrow(dim, 1, g.shape[shift]-1))
    return torch.cat((first, inner, last), dim=dim)


def unit(x):
    return F.normalize(x, dim=2, eps=1e-12)


def remove(columns, ray):
    return columns - ray.unsqueeze(-1)*(ray.unsqueeze(-1)*columns).sum(dim=2, keepdim=True)


def basis(phase, disagreement, ridge, mode):
    """Columns have unit RMS and are orthogonal to the two fixed directions."""
    h,w = phase.shape[-2:]
    grid_y = torch.cos(torch.linspace(0,torch.pi,h,device=phase.device))[:, None]
    grid_x = torch.cos(torch.linspace(0,torch.pi,w,device=phase.device))[None, :]
    envelope = torch.stack((torch.ones_like(grid_y*grid_x), grid_y.expand(h,w),
                            grid_x.expand(h,w),grid_x*grid_y), dim=-1)
    f = phase-phase.mean(2,keepdim=True)
    dx,dy = (smooth_gradient(f,j) for j in (-1,-2))
    stack = torch.cat((dx.unsqueeze(-1)*envelope,dy.unsqueeze(-1)*envelope),dim=-1)
    if mode == "shifted":
        stack = torch.roll(stack,(h//4,w//2),dims=(-3,-2))
    grids = stack.transpose(1,2).flatten(2,4)
    a = unit(vector(disagreement))
    dr = vector(ridge)
    a1 = unit(dr-a*(dr*a).sum(2,keepdim=True))
    raw = remove(remove(grids,a),a1)
    gram = raw.transpose(2,3)@raw
    value, axes = torch.linalg.eigh(gram)
    cutoff = 1e-6*value.amax(-1,keepdim=True).clamp_min(1e-15)
    assert (value[:,:,-1] > 0).all()
    valid = value>cutoff
    whitener = (axes*torch.where(valid,value.clamp_min(1e-15).rsqrt(),0).unsqueeze(-2))@axes.transpose(2,3)
    z = (raw@whitener)*(raw.shape[2]**.5)
    gram = (z.transpose(2,3)@z)/raw.shape[2]
    rank = gram.diagonal(dim1=-1,dim2=-2).sum(-1)
    torch.testing.assert_close(rank,valid.sum(-1).float(),rtol=2e-3,atol=3e-3)
    assert rank.min()>7.98, float(rank.min())
    assert (z*a.unsqueeze(-1)).sum(2).div(raw.shape[2]**.5).abs().max()<.003
    assert (z*a1.unsqueeze(-1)).sum(2).div(raw.shape[2]**.5).abs().max()<.003
    return z


def coordinates(z, field_error):
    q = vector(field_error)
    return (z.transpose(2,3)@q.unsqueeze(-1)).squeeze(-1)/z.shape[2]


def reconstruct(z, coefs, like):
    return field((z@coefs.unsqueeze(-1)).squeeze(-1),like)


def limit(coef, budget):
    a = torch.linalg.vector_norm(coef,dim=-1)
    return coef*(budget/a.clamp_min(1e-12)).clamp_max(1).unsqueeze(-1)


def pool(field):
    return F.adaptive_avg_pool2d(field,(2,2)).flatten(1)


def descriptors(pack, mode):
    n,_,t,h,w = pack.query.shape
    age = pack.query[:, -2:, :, 0, 0].transpose(1,2)
    if mode == "lead":
        return age
    hist,err = pack.support[:,:8],pack.support[:,8:]
    if mode == "unsigned":
        err = err.abs()
    elif mode == "mismatched":
        err = torch.roll(err,(h//4,w//2),dims=(-2,-1))
    # Pool every supplied support and issued channel into the same fixed quadrants.
    support = torch.cat((pool(hist),pool(err)),dim=1)
    query = pool(pack.query[:,:8].transpose(1,2).reshape(n*t,8,h,w)).reshape(n,t,-1)
    return torch.cat((age, support[:,None].expand(-1,t,-1), query), dim=2)


def weights(rows, device):
    count = rows.file.map(rows.groupby("file").size())
    return torch.tensor(1./count.to_numpy(),device=device,dtype=torch.float32)


def fit(x,y,w,penalty):
    a = w[:,None,None]
    mean = (x*a).sum((0,1),keepdim=True)/(a.sum()*x.shape[1])
    scale = (((x-mean).square()*a).sum((0,1),keepdim=True)/(a.sum()*x.shape[1])).sqrt().clamp_min(.01)
    q = (x-mean)/scale
    q = torch.cat((q,torch.ones_like(q[:,:,:1])),dim=-1)
    aa = (q*a.sqrt()).flatten(0,1).double()
    yy = (y*a.sqrt()).flatten(0,1).double()
    mat = aa.T@aa/(a.sum()*x.shape[1])
    lam = torch.eye(mat.shape[0],device=x.device,dtype=mat.dtype)*penalty
    lam[-1,-1] = 0
    coef = torch.linalg.solve(mat+lam,(aa.T@yy)/(a.sum()*x.shape[1])).float()
    return dict(mean=mean,scale=scale,coef=coef)


def infer(x,head):
    q = (x-head["mean"])/head["scale"]
    return torch.cat((q,torch.ones_like(q[:,:,:1])),dim=-1)@head["coef"]


def tune(x,y,target_scale,rows):
    w = weights(rows,x.device)
    group = rows.group.to_numpy()
    results = []
    for g in sorted(set(group)):
        j = np.flatnonzero(group==g)
        i = np.flatnonzero(group!=g)
        for lam in DOSES:
            pred = infer(x[j],fit(x[i], y[i], w[i], lam))
            res = ((pred-y[j])*target_scale[j]).square().sum(-1).mean(1)
            results.append((g,lam,float((res*w[j]).sum()/w[j].sum())))
    cost = [np.mean([v for _,p,v in results if p==lam]) for lam in DOSES]
    lam = DOSES[int(np.argmin(cost))]
    return fit(x,y,w,lam),lam,results


@torch.inference_mode()
def oracle(z,e,budget,mask=None):
    """Trust-region optimum for the fixed basis and a full-grid energy cap."""
    if mask is None:
        co = limit(coordinates(z,e),budget)
        return 2*(co*coordinates(z,e)).sum(-1)-co.square().sum(-1)
    valid = mask.to(z.device).unsqueeze(1).expand_as(e)
    wt = vector(valid).float()
    c = vector(e)
    q = z.transpose(2,3)
    den = wt.sum(2).clamp_min(1)
    gram = (q@(z*wt.unsqueeze(-1)))/den.unsqueeze(-1).unsqueeze(-1)
    rhs = (q@(c*wt).unsqueeze(-1)).squeeze(-1)/den.unsqueeze(-1)
    value,axes = torch.linalg.eigh(gram)
    rhs_axes = (rhs.unsqueeze(-2)@axes).squeeze(-2)
    value = value.clamp_min(1e-8)
    lo = torch.zeros_like(budget)
    hi = rhs_axes.norm(dim=-1)/budget.clamp_min(1e-20)
    for _ in range(24):
        lam = (lo+hi)*.5
        over = (rhs_axes/(value+lam.unsqueeze(-1))).norm(dim=-1)>budget
        lo,hi = torch.where(over,lam,lo),torch.where(over,hi,lam)
    coef = limit(rhs_axes/(value+hi.unsqueeze(-1)),budget)
    return (2*coef*rhs_axes-value*coef.square()).sum(-1)
