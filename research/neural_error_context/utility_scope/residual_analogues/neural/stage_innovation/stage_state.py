"""Free Haar-series residual state driven by measured single-trajectory increments."""

import torch
from torch import nn

from band_basis import join, norm, tile, untile
from detail_state import BASE, DetailState, VELOCITY_UNIT, WIDTH, encode_inputs, haar_pack
from stage_directions import group, project, q_basis, step, ungroup

ARMS=("ordered","time_wrong","space_wrong","physical","parallel_ordered")


def _reshape(a,reference):
    wave=tile(reference)
    return untile(ungroup(a,wave),reference)


def input_fields(bank,arm):
    e,common=encode_inputs(bank,"state_native")
    x,b=(bank[k] for k in ("x","native"))
    center=.5*(bank[BASE]+bank["ordinary_logit"])
    if arm=="physical":
        a,z=step(b,x,1),step(b,x,4)
    else:
        a,z=bank["stage33"]-bank["stage66"],bank["stage0"]-bank["stage33"]
    if arm=="time_wrong":
        a,z=(g.roll(5,dims=2) for g in (a,z))
    if arm=="space_wrong":
        a,z=(g.roll((8,16),dims=(-2,-1)) for g in (a,z))
    # This common radius is available without the denoising history.
    radius=norm(group(tile(b-center)))
    cues=[]
    for vector in (a,z):
        compact=group(tile(vector))
        cue=compact*radius/norm(compact).clamp_min(1e-10)
        cues.append(haar_pack(_reshape(cue,b)))
    return e,torch.cat((common,*(a.div(VELOCITY_UNIT).asinh() for a in cues)),dim=1)


def common_span(bank):
    p,o,b=(bank[k] for k in (BASE,"ordinary_logit","native"))
    return q_basis([group(tile(o-p)),group(tile(b-.5*(p+o)))])


def decode(fields,span):
    raw=join((fields[:,:6],fields[:,6:]))
    vx=group(tile(raw))
    projected=project(vx,span).float()
    return _reshape(projected,raw)


class StageState(DetailState):
    def __init__(self):
        super().__init__()
        self.local=nn.Conv3d(48,WIDTH,(1,3,3),padding=(0,1,1))
        self.six=nn.Conv3d(WIDTH,8,1)
        nn.init.zeros_(self.six.weight)
        nn.init.zeros_(self.six.bias)
