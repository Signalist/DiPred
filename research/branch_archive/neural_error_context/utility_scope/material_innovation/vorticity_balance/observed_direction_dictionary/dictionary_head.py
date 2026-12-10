"""Learn a local rotation in a lawful within-window error dictionary."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from actual_transfer_model import ActualPredictorReadout
from conditioned_model import signed_support
from fit_predictor_span import project
from residual_coordinates import previous_clock
from two_forecast_operator import orthogonal

ARMS = ("signed_dictionary","motion_dictionary","shifted_dictionary","free_tangent","amplitude_only")
EPS = 1e-14


def tiles(x):
    return F.avg_pool3d(x,(1,4,4))


def expand(x):
    return x.repeat_interleave(4,dim=-2).repeat_interleave(4,dim=-1)


def energy(x):
    return tiles(x.square().sum(1,keepdim=True))


def unit(x):
    return x/expand(energy(x).clamp_min(EPS).sqrt())


def lift(encoded):
    field = signed_support(encoded)
    return F.interpolate(field,size=(6,32,64),mode="trilinear",align_corners=False)


def make_dictionary(data, audit=False):
    error = lift(data.sound)
    movement = lift(data.movement)
    mismatch = error.roll(16,dims=-1)
    base = energy(error).clamp_min(EPS).sqrt()
    if audit:
        for field in (movement,mismatch):
            supplied = (energy(field)>EPS) & (energy(error)>EPS)
            normalized = unit(field)*expand(base)
            torch.testing.assert_close(energy(normalized)[supplied],energy(error)[supplied],
                                       atol=1e-9,rtol=2e-5)
    # The coefficient norm and energy use the frozen action. The three arms differ
    # only by direction, with common zero support locations.
    usable = (energy(error)>EPS) & (energy(movement)>EPS) & (energy(mismatch)>EPS)
    mask = expand(usable)
    return tuple(unit(x)*mask for x in (error,movement,mismatch))


@dataclass
class DirectionPacket:
    base: object
    action: torch.Tensor
    direction: tuple

    def __len__(self):
        return len(self.base)


def normalized_fixed(candidate, action):
    a,b = energy(action),energy(candidate)
    scale = torch.where(a>EPS,(a/b.clamp_min(EPS)).sqrt(),torch.ones_like(a))
    return candidate*expand(scale)


def tangent(x,action,d1,d2):
    field = project(x,d1,d2)
    return orthogonal(field,action)


class DictionaryHead(nn.Module):
    def __init__(self):
        super().__init__()
        inherited = ActualPredictorReadout()
        self.query = inherited.query
        self.past = inherited.past
        self.join = inherited.join
        self.weights = nn.Conv3d(20,6,1)
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)

    def forward(self,item,i,arm):
        base = item.base.fine
        data = base.data
        q,s,r,v,d = base.reading(i,0,"pooled_free")
        q = self.query(q)
        s = self.past(s).unsqueeze(2).expand(-1,-1,q.shape[2],-1,-1)
        hidden = self.join(torch.cat((q,previous_clock(q,r),s),dim=1))
        c = self.weights(hidden)
        coeff = expand(F.avg_pool3d(c,(1,2,2)))
        initial = item.action[i]
        if arm=="amplitude_only":
            amount = 2*coeff.mean(1,keepdim=True).sigmoid()
            proposal = initial*amount
        else:
            if arm=="free_tangent":
                local = c.unflatten(1,(2,3)).mean(2)
                candidates = F.interpolate(local,size=initial.shape[-3:],mode="trilinear",align_corners=False)
            else:
                library = item.direction[ARMS.index(arm)][i]
                candidates = torch.einsum("nktij,nckij->nctij",coeff,library)/6
            predicted = candidates*expand(energy(initial).clamp_min(0).sqrt())
            d2 = data.native[i]-data.centers[i,1]
            displacement = tangent(predicted,initial,d,d2)
            proposal = normalized_fixed(initial+displacement,initial)
        return v+proposal,proposal,hidden


@torch.inference_mode()
def predict(model,item,arm):
    all_ids = torch.arange(len(item),device=item.action.device)
    pairs = [model(item,i,arm)[:2] for i in all_ids.split(8)]
    return tuple(torch.cat(t) for t in zip(*pairs))
