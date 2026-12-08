"""Reconstruct frozen real two-branch points and matching Native query inputs."""

import numpy as np
import torch

from blend_state_model import projection
from fit_anchor import OUT as PRIOR, packet
from fit_second_query import scope_second
from inspect_directions import predict
from replay_substitute import native_book
from split_field_net import inputs

FROZEN=42


@torch.inference_mode()
def frozen_fields(p, where, ids):
    H=p.history[ids]
    direction=p.axis[ids]
    scalar=predict(p,"scalar_mix",where/"scalar_mix",ids)
    free=predict(p,"native_free",where/"native_free",ids)-H
    observed=predict(p,"observation_only",where/"observation_only",ids)-H
    free-=projection(free,direction)
    observed-=projection(observed,direction)
    norm=lambda v:v.square().sum((1,3,4),keepdim=True).sqrt()
    a,b=norm(observed),norm(free)
    assert not ((a==0)&(b>1e-8)).any()
    scaled=observed*(b/a.clamp_min(1e-20))
    torch.testing.assert_close(norm(scaled),b,rtol=5e-6,atol=1e-7)
    return scalar+scaled


def assemble(rows,raw,book,idx,found_stamp,tag,scope,extra=None):
    p=packet(raw,book)
    where=PRIOR/str(FROZEN)/str(tag)
    idx=np.asarray(idx)
    centre=frozen_fields(p,where,idx).clone()
    if extra is None:
        extra, stamp=native_book(rows,raw)
    else:
        stamp="matched_old_cache"
    twin, identity=scope_second(rows,found_stamp,tag,scope)
    assert torch.equal(twin["h"],book["h"])
    model=inputs(raw["x"][idx],raw["signed"][idx],raw["rate"][idx],book["h"][idx],extra["native"][idx],twin["s"][idx],centre)
    return model,dict(raw_native=stamp,history_twin=identity)
