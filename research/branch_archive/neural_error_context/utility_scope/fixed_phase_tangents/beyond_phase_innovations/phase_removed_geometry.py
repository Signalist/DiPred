"""Generate physically matched two-direction innovations after forecast-space projection."""

import torch
from torch.nn import functional as F

from phase_basis import vector, rms
from phase_state import tangents

ARMS=("native_innovation","history_innovation","shifted_innovation")


def recent(x,lag):
    return ((x[:,:,lag:]-x[:,:,:-lag])[:,:,-4:]).mean(2,keepdim=True)


def increment(point,x,rate):
    prev1=torch.cat((x[:,:,-1:],point[:,:,:-1]),dim=2)
    prev2=torch.cat((x[:,:,-2:],point[:,:,:-2]),dim=2)
    return point-torch.where(rate[:,None,None,None,None]==1,prev2,prev1)


def existing_span(anchor,base,native,intermediate):
    d=tangents(anchor-anchor.mean(2,keepdim=True)).permute(0,3,2,4,5,1).flatten(2,4)
    n,lead,dim,_=d.shape
    stages=torch.stack((vector(anchor-native),vector(intermediate-anchor),vector(base-intermediate)),dim=-1)
    constants=torch.eye(2,device=d.device,dtype=d.dtype).repeat_interleave(dim//2,dim=0)
    constants=constants.reshape(1,1,dim,2).expand(n,lead,-1,-1)
    records=torch.cat((d,stages,constants),dim=-1).double()
    norm=records.square().mean(2,keepdim=True).sqrt().clamp_min(1e-20)
    q=records/norm/dim**.5
    values,axis=torch.linalg.eigh(q.transpose(2,3)@q)
    keep=values>values[:,:,-1:].clamp_min(1e-14)*1e-7
    unit=(q@axis)*torch.where(keep,values.clamp_min(1e-14).rsqrt(),0).unsqueeze(-2)
    return unit


def bands(z):
    coarse=F.avg_pool3d(z,(1,3,3),stride=1,padding=(0,1,1),count_include_pad=False)
    return torch.stack((vector(coarse),vector(z-coarse)),dim=-1).double()


def omit(q,d):
    return d-q@(q.transpose(2,3)@d)


def normalize(d):
    """Gram-Schmidt retaining directional identity for the physical low/detail terms."""
    first=d[:,:,:,0]
    a=first.square().mean(2).sqrt()
    u=first/a.clamp_min(1e-13).unsqueeze(-1)
    second=d[:,:,:,1]
    second=second-(second*u).mean(2,keepdim=True)*u
    b=second.square().mean(2).sqrt()
    v=second/b.clamp_min(1e-13).unsqueeze(-1)
    return torch.stack((u,v),dim=-1), (a>1e-11)&(b>1e-11)


def make(x,n,h,anchor,base,rate,budget,intermediate):
    assert set(rate.unique().tolist()) <= {1,2}
    d=increment(n,x,rate)-increment(h,x,rate)
    last=torch.where(rate[:,None,None,None,None]==1,recent(x,2),recent(x,1))
    h_older=increment(h,x,rate)-last
    basis=existing_span(anchor,base,n,intermediate)
    shift=(x.shape[-2]//4,x.shape[-1]//2)
    sources=(d,h_older,d.roll(shift,dims=(-2,-1)))
    components,coverage={},[]
    for k,v in zip(ARMS,sources):
        z=omit(basis,bands(v))
        mat,keep=normalize(z)
        cross=(basis.transpose(2,3)@mat)/(z.shape[2]**.5)
        assert (cross.abs()*keep[:,:,None,None]).max()<3e-6
        components[k]=mat
        coverage.append(keep)
    common=torch.stack(coverage,dim=0).all(0)
    # Use rank and budget zero for every arm on the same degenerate sample-lead.
    radius=(budget*common).contiguous()
    for k in components:
        a=(components[k]*common[:,:,None,None]).float()
        eye=torch.eye(2,device=a.device).reshape(1,1,2,2)*common[:,:,None,None]
        precise=a.double()
        torch.testing.assert_close((precise.transpose(2,3)@precise)/a.shape[2],eye.double(),atol=5e-6,rtol=7e-6)
        components[k]=a
    return components,radius,common


def coefficient_terms(D,y):
    return ((D.transpose(2,3)@vector(y).unsqueeze(-1)).squeeze(-1))/D.shape[2]


def field(D,z,base):
    u=(D@z.unsqueeze(-1)).squeeze(-1)
    return u.reshape(base.shape[0],base.shape[2],base.shape[1],*base.shape[-2:]).transpose(1,2)


def work_cap(base,anchor,n,h):
    # Zero issued-update rows stay zero; limited by both achieved and available budgets.
    return torch.minimum(rms(base-anchor),rms(n-h))
