"""Normalize local vector coordinates, then decode a true physical residual."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from actual_transfer_model import ActualPredictorReadout
from episode_model import UNIT, basis_context
from fine_query import pool
from fit_predictor_span import project
from residual_coordinates import previous_clock

ARMS = ("observed_metric", "rotated_metric", "unit_metric")


def multiply(matrix, field):
    return torch.einsum("nhwij,njthw->nithw", matrix, field)


def inverse(m):
    a, b, _, d = m.flatten(-2).unbind(-1)
    entries = torch.stack((d,-b,-b,a),dim=-1).unflatten(-1,(2,2))
    return entries/(a*d-b.square())[:, :, :, None, None]


def make_metric(past):
    change = past.diff(dim=2)/UNIT
    a,b = change.unbind(dim=1)
    moments = torch.stack((a.square(),a*b,b.square()),dim=1).mean(dim=2)
    tile = F.avg_pool2d(moments,4)
    grid = F.interpolate(tile, size=(16,32), mode="bilinear",align_corners=False)
    xx, xy, yy = grid.permute(0,2,3,1).unbind(-1)
    denominator = xx+yy+2e-6
    xx, xy, yy = 2*(xx+1e-6)/denominator, 2*xy/denominator, 2*(yy+1e-6)/denominator
    xx, xy, yy = .35+.65*xx, .65*xy, .35+.65*yy
    cov = torch.stack((xx,xy,xy,yy),dim=-1).unflatten(-1,(2,2))
    identity = torch.eye(2,dtype=past.dtype,device=past.device)
    # Symmetric square root of a positive definite 2-by-2 matrix.
    det = (xx*yy-xy.square()).sqrt()
    root = (cov+det[...,None,None]*identity)/(2+2*det).sqrt()[...,None,None]
    rotated = root.flip((-1,-2)).clone()
    rotated[...,0,1] *= -1
    rotated[...,1,0] *= -1
    return root, rotated, identity.expand_as(root), cov


def coordinates(data, root):
    untwist = inverse(root)
    history = multiply(untwist,pool(data.past))
    base = data.centers[:,0]
    anchor = multiply(untwist,pool(base))
    dist = (data.native-base, data.history-base, data.direction)
    described = [(multiply(untwist,pool(direction))/UNIT).asinh() for direction in dist]
    drift = (anchor-previous_clock(anchor,data.rates))/UNIT
    q = torch.cat((basis_context(history,anchor,data.elapsed),*described,drift.asinh()),dim=1)
    past = F.interpolate(data.sound,size=(16,32),mode="bilinear",align_corners=False)
    velocity = past[:,:12].sinh().unflatten(1,(2,6))
    transformed = multiply(untwist,velocity)
    a,b = velocity.norm(dim=1), transformed.norm(dim=1)
    fraction = torch.where(a > 1e-10, b/a.clamp_min(1e-10), 1.)
    support = torch.cat((transformed.flatten(1,2).asinh(),(past[:,12:].sinh()*fraction).asinh()),dim=1)
    return q,support


@dataclass
class MetricInputs:
    physical: object
    root: torch.Tensor
    query: torch.Tensor
    support: torch.Tensor

    def __len__(self):
        return len(self.physical)


@torch.no_grad()
def prepare(data, audit=False):
    observed, rotated, unit, cov = make_metric(data.past)
    if audit:
        torch.testing.assert_close(observed@observed,cov,rtol=2e-5,atol=1e-7)
        trace = (observed@observed).diagonal(dim1=-2,dim2=-1).sum(-1)
        torch.testing.assert_close(trace,torch.full_like(trace,2.))
        torch.testing.assert_close(inverse(observed)@observed,unit,rtol=1e-5,atol=2e-7)
        torch.testing.assert_close(torch.det(rotated),torch.det(observed),rtol=1e-5,atol=1e-6)
    return {name:MetricInputs(data,root,*coordinates(data,root))
            for name,root in zip(ARMS,(observed,rotated,unit))}


class MetricReadout(ActualPredictorReadout):
    def forward(self, q, support, rate, root):
        x = self.query(q)
        y = self.past(support).unsqueeze(2).expand(-1,-1,x.shape[2],-1,-1)
        state = self.join(torch.cat((x,previous_clock(x,rate),y),dim=1))
        raw = multiply(root,self.readout(state))
        lifted = F.interpolate(raw,size=(20,32,64),mode="trilinear",align_corners=False)
        return UNIT*lifted,state


def issue(model, item, ix):
    d = item.physical
    raw,z = model(item.query[ix],item.support[ix],d.rates[ix],item.root[ix])
    correction = project(raw,d.direction[ix],d.native[ix]-d.centers[ix,1])
    return d.centers[ix,0]+correction, correction, z


@torch.inference_mode()
def predict(model, item):
    results = [issue(model,item,ii)[:2] for ii in torch.arange(len(item),device=item.root.device).split(8)]
    return tuple(torch.cat(part) for part in zip(*results))
