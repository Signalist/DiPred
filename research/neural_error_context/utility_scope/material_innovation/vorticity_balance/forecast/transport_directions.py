"""Discretize and differentiate the pressure-free transport balance on the issued grid."""

import torch
from torch.nn import functional as F

from learned_basis import field_from, tiles

ARMS = ("native_balance", "time_only", "advection_only", "time_mismatch", "space_mismatch",
        "midpoint_balance", "native_motion", "observed_motion")
FOCAL = ARMS[0]


def curl(u, dx, dy):
    a,b = u.unbind(1)
    return ((b[...,1:-1,2:]-b[...,1:-1,:-2])/(2*dx)
            -(a[...,2:,1:-1]-a[...,:-2,1:-1])/(2*dy))


def components(field, last, dx, dy, dt):
    # One common backward stencil includes the first and final forecast frames.
    omega = curl(torch.cat((last,field),dim=2),dx,dy)
    tendency = omega.diff(dim=1)[...,1:-1,1:-1]/dt
    u,v = field[...,2:-2,2:-2].unbind(1)
    dw_dx = (omega[:,1:,1:-1,2:]-omega[:,1:,1:-1,:-2])/(2*dx)
    dw_dy = (omega[:,1:,2:,1:-1]-omega[:,1:,:-2,1:-1])/(2*dy)
    return tendency,u*dw_dx+v*dw_dy


def known_terms(x, dx, dy, dt):
    t,a = components(x[:,:,1:],x[:,:,:1],dx,dy,dt)
    return t[:,-8:].mean(1,keepdim=True),a[:,-8:].mean(1,keepdim=True)


def adjoints(field, last, dx, dy, dt, known, replace=False):
    with torch.enable_grad():
        q = field.detach().clone().requires_grad_(True)
        t,a = components(q,last,dx,dy,dt)
        transport = t+a
        tendency,advection = (v-w for v,w in zip((t,a),known))
        z = tendency+advection
        sources = {"native_balance":z.detach()} if replace else {
            "native_balance":z.detach(), "time_only":tendency.detach(), "advection_only":advection.detach(),
            "time_mismatch":z.detach().roll(5,dims=1),
            "space_mismatch":z.detach().roll((7,15),dims=(-2,-1))}
        result = {}
        for i,(name,drive) in enumerate(sources.items()):
            gradient, = torch.autograd.grad(transport,q,grad_outputs=drive,retain_graph=i<len(sources)-1)
            result[name] = -gradient
    return result


def group(field):
    # Group five contiguous leads per spatial tile and carry the complete vector components.
    n,h,w,c,t,ny,nx = tiles(field).shape
    return tiles(field).reshape(n,h,w,c,t//5,5,ny,nx).permute(0,4,1,2,3,5,6,7).flatten(4)


def ungroup(groups, shape):
    n,c,t,_,_ = shape
    _,_,h,w,_ = groups.shape
    return field_from(groups.reshape(n,t//5,h,w,c,5,8,16).permute(0,2,3,4,1,5,6,7).flatten(4,5))


def scalar(a,b):
    return (a*b).sum(-1,keepdim=True)


def length(z):
    return torch.linalg.vector_norm(z,dim=-1,keepdim=True)


def unit(z):
    return torch.where(length(z)>1e-10,z/length(z).clamp_min(1e-10),0.)


def remove(z, basis):
    for v in basis:
        z = z-v*scalar(v,z)
    return z


def features(x, state):
    n,c,t,h,w = x.shape
    history_motion = (x[:,:,-8:]-x[:,:,-9:-1]).square().mean(2,keepdim=True).sqrt()
    activity = group(history_motion.expand(n,c,t,h,w)).square().mean(-1,keepdim=True).sqrt()
    activity = (activity/activity.mean((1,2,3),keepdim=True).clamp_min(1e-8)).asinh()-0.881373587
    known = F.pad(state,(2,2,2,2))[:,None].expand(n,c,t,h,w)
    local = group(known)
    signed = local.mean(-1,keepdim=True)
    scale = local.square().mean((1,2,3,4),keepdim=True).sqrt()
    return torch.cat((torch.ones_like(activity),activity,(signed/scale.clamp_min(1e-8)).asinh()),dim=-1)


def build(bank, table):
    x = bank["x"].double()
    b,mid = (bank[k].double() for k in ("native","midpoint"))
    dx,dy = float(table.dx.iloc[0]),float(table.dy.iloc[0])
    assert table.dx.eq(dx).all() and table.dy.eq(dy).all()
    dt = x.new_tensor(table["dt"].to_numpy())[:,None,None,None]
    obs = known_terms(x,dx,dy,dt)
    last = x[:,:,-1:]
    candidates = adjoints(b,last,dx,dy,dt,obs)
    candidates["midpoint_balance"] = adjoints(mid,last,dx,dy,dt,obs,replace=True)[FOCAL]
    candidates["native_motion"] = b-torch.cat((x[:,:,-4:],b[:,:,:-4]),dim=2)
    repeat = -(-b.size(2)//4)
    candidates["observed_motion"] = (x[:,:,-4:]-x[:,:,-8:-4]).repeat(1,1,repeat,1,1)[:,:,:b.size(2)]
    pair = unit(group((bank["native_endpoint"]-bank["history_endpoint"]).double()))
    delta = remove(group(b-mid),[pair])
    span = [pair,unit(delta)]
    matched = {k:remove(group(v),span) for k,v in candidates.items()}
    available = torch.stack([length(z)>1e-9 for z in matched.values()]).all(0)
    radius = length(delta)*available
    normalized = {k:unit(z)*radius for k,z in matched.items()}
    span_error = max(float((scalar(z,v).abs()/length(z).clamp_min(1e-8)).max()) for z in normalized.values() for v in span)
    norm_error = max(float((length(z)-radius).abs().max()) for z in normalized.values())
    assert max(span_error,norm_error)<1e-7
    return normalized,features(x,obs[0]+obs[1]),dict(span_overlap=span_error,norm_discrepancy=norm_error,
                                                    nonzero_fraction=available.double().mean().item())


def derivative_check(bank, table):
    x = bank["x"][:1].double()
    z = bank["native"][:1].double()
    row = table.iloc[0]
    d = x-torch.cat((x[:,:,:1],x[:,:,:-1]),2)
    dt = z.new_tensor(row["dt"])
    scales = (float(row.dx),float(row.dy),dt)
    state = known_terms(x,*scales)
    g = adjoints(z,x[:,:,-1:],*scales,state,replace=True)[FOCAL]
    def energy(p):
        diff = sum(components(p,x[:,:,-1:],*scales))-sum(state)
        return .5*diff.square().sum()
    h = 1e-5
    fd = (energy(z+h*d)-energy(z-h*d))/(2*h)
    implied = -(g*d).sum()
    gap = float((fd-implied).abs()/max(float(fd.abs()),float(implied.abs()),1e-12))
    assert gap<2e-6,(fd,implied,gap)
    return dict(finite_difference=float(fd),adjoint=float(implied),relative_error=gap)
