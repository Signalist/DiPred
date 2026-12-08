"""Use observed directional alignment to read out lawful issued coefficients."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn

from edge_state import align_norm, expand
from episode_model import UNIT, coarse
from flux_context import AGES_04, moment
from interaction import blend_weight, momentum_directions
from probe_flux_direction import divergence, inner, norm, orthogonal, ungroup, unit
from support_age import estimate, physical_history

ARMS = ("signed_support", "mismatched_support", "motion_support", "unsigned_support")
WIDTH = 12


@dataclass
class ReaderInputs:
    anchor: torch.Tensor
    query: torch.Tensor
    contact: torch.Tensor
    alignment: dict
    directions: torch.Tensor

    def __len__(self):
        return len(self.anchor)


def spatial_blocks(field):
    n,c,t,h,w = field.shape
    return field.reshape(n,c,t,h//4,4,w//4,4).permute(0,2,3,5,1,4,6).flatten(4)


def averaged_query(query):
    n,c,_,_,_ = query.shape
    return query.reshape(n,c,4,5,2,4,4,4).mean((3,5,7))


def match_error(error, alternative):
    magnitude = norm(error)
    alternative = align_norm(alternative.movedim(-1, 1), magnitude.movedim(-1, 1)).movedim(1, -1)
    torch.testing.assert_close(norm(alternative), magnitude, rtol=3e-6, atol=1e-10)
    return alternative


@torch.no_grad()
def build_reader(meta, blend, x, b, h, e, edges, short):
    _, endpoints, _, _ = momentum_directions(meta, blend, x, b, h, e, edges.anchor)
    issued = torch.stack(endpoints, dim=1).to(edges.anchor)
    visible = coarse(physical_history(x, x.new_tensor(meta.rate.to_numpy())))
    auxiliary, actual, last, previous = (t.double() for t in estimate(short, visible, AGES_04, 1))
    dx, dy = [torch.as_tensor(meta[k].to_numpy(), dtype=torch.float64, device=x.device)[:,None,None,None]*4
              for k in ("dx_m", "dy_m")]
    weight = blend_weight(meta, blend, x)
    known = last + weight*(auxiliary-last)
    difference = unit(spatial_blocks(auxiliary-last), 1e-9)
    first = spatial_blocks(divergence(moment(last), dx, dy)*.04)
    second = spatial_blocks(divergence(moment(auxiliary), dx, dy)*.04)
    v_h = unit(orthogonal(first, (difference,)), 1e-10)
    v_e = unit(orthogonal(second, (difference, v_h)), 1e-10)
    residual = spatial_blocks(actual-known)
    sign = [residual,
            match_error(residual, residual.flip(1)),
            match_error(residual, spatial_blocks(actual-previous))]
    alignments = [torch.cat((inner(s,v_h), inner(s,v_e)), dim=-1).movedim(-1,1) for s in sign]
    alignments.append(alignments[0].abs())
    alignment = {arm: (val / UNIT).asinh().to(x) for arm,val in zip(ARMS, alignments)}
    actual_tile = spatial_blocks(actual).reshape(len(x),4,2,4,2,16).mean(-1)
    gap = norm(spatial_blocks(auxiliary-last))
    energy = torch.cat((norm(residual), norm(first), norm(second), gap), -1)
    age = torch.as_tensor(AGES_04,device=x.device,dtype=torch.float64)[None,:,None,None,None]
    known_weight = weight.view(-1,1,1,1,1)
    keys = torch.cat(((actual_tile/UNIT).asinh(),(energy/UNIT).asinh(),
                       (-age/10).expand_as(gap), known_weight.expand_as(gap)), -1).movedim(-1,1)
    q = averaged_query(edges.query)
    q = torch.cat((q, weight.to(q).expand_as(q[:, :1])), 1)
    return ReaderInputs(edges.anchor, q, keys.to(x), alignment, issued)


class MomentumReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(19, WIDTH, 3, padding=1), nn.SiLU(), nn.Conv3d(WIDTH, WIDTH, 1))
        self.key = nn.Conv3d(8, WIDTH, (1,3,3), padding=(0,1,1))
        self.value = nn.Conv3d(10, WIDTH, (1,3,3), padding=(0,1,1))
        self.head = nn.Sequential(nn.Conv3d(2*WIDTH, WIDTH, 3, padding=1), nn.SiLU(), nn.Conv3d(WIDTH, 2, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, data, ids, arm):
        query = self.query(data.query[ids])
        context = data.contact[ids]
        values = self.value(torch.cat((context, data.alignment[arm][ids]), 1))
        pair = (torch.einsum("ncijk,ncsjk->nisjk", query, self.key(context)) / sqrt(WIDTH)).softmax(2)
        state = torch.einsum("nisjk,ncsjk->ncijk", pair, values)
        coefficient = self.head(torch.cat((query, state), 1)) * UNIT
        field = (coefficient.unsqueeze(-1)*data.directions[ids]).sum(1)
        correction = expand(ungroup(field.contiguous()))
        return data.anchor[ids]+correction, correction, state, pair
