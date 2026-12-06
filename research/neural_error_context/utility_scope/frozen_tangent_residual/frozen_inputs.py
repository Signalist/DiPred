"""Reconcile frozen references and compute legal rank-one physical coefficient features."""

from pathlib import Path
import inspect

import numpy as np
import pandas as pd
import torch

from direction_data import by_ref, prepare, subsets
from episode_data import Support
from issue_panel import load_panel
from kinematics_data import digest
from latent_tangent_probe import STEPS, generator, jvp, unit
from local_data import derive, identity
from noise_span_probe import bank, basis, remove
from oracle_panel import patch, unpatch
from projected_phase import short_issues, slices
from score_directions import IDS
from signed_transition import relative_steps


ANCHORS=("simple_refit","prior_final")
ARMS=("conditioned","shifted","normal","deterministic")
HISTORY="strong_state_history"
HISTORY_ARM="history_only_refit"
DATA_FIELDS=("native","ordinary_logit","fforma6","empirical","simple_refit","prior_final")


def load_registered(roles,history,helper):
    parts={}
    indices=[]
    archive={}
    for role in roles:
        data=prepare(role)
        ids=subsets(data,role)
        more=derive(role,data,ids,history,helper)
        issued=by_ref(data["refs"][ids])
        fields={k:issued[k] for k in DATA_FIELDS}
        fields.update(x=data["x"][ids],y=data["y"][ids],strong_state_history=more["h"])
        for k,v in fields.items():
            parts.setdefault(k,[]).append(v.float().cuda())
        indices.extend(more["meta"])
        archive[role]=identity(role)
    table=pd.DataFrame(indices)
    assert not table.duplicated(IDS).any()
    return {k:torch.cat(v) for k,v in parts.items()},table,archive


def load_activity(split):
    table,raw,receipt=load_panel()
    idx=np.flatnonzero(table.phase.eq(split))
    table=table.iloc[idx].reset_index(drop=True)
    keys=(*DATA_FIELDS,"x","y",HISTORY)
    return {k:raw[k][idx] for k in keys},table,receipt["cache_sha"]


def shifted(u):
    return u.unflatten(2,(4,5)).roll(2,dims=3).flatten(2,3)


def expansion(residual):
    e=residual.unflatten(2,(3,4))
    e=(e-e.mean(3,keepdim=True)).flatten(2,3)
    return unit(torch.cat((e,e[:,:,4:]),dim=2))


def local_rms(v):
    return v.square().mean(-1).clamp_min(0).sqrt()


def window_scale(x):
    s=x[:,:,-8:].diff(dim=2).square().mean((1,2,3,4)).sqrt()
    return s.clamp_min(2e-5)[:,None,None,None]


def context(x,centre,issued,hist,companion,error):
    last=x[:,:,-1:]
    trend=(last-x[:,:,-5:-4]).expand_as(centre)
    recent=error[:,:,-4:].mean(2,keepdim=True).expand_as(centre)
    velocity=relative_steps(centre,last)
    a=centre-last
    b=issued-centre
    c=hist-centre
    d=companion-centre
    u=relative_steps(issued,last)
    w=relative_steps(hist,last)
    return (a,b,c,d,velocity,u,w,trend,recent),window_scale(x)


def context_fields(x,centre,issued,hist,companion,error):
    dynamic,scale=context(x,centre,issued,hist,companion,error)
    # Constant-within-cell observed fields have zero dynamic projection. Also
    # include their uncentred magnitude and a time-dependent observed increment.
    dynamic=list(dynamic)
    observed_change=x[:,:,-5:].diff(dim=2)
    observed_change=torch.cat((observed_change,observed_change),dim=2)
    observed_change=torch.cat((observed_change,observed_change,observed_change[:,:,:4]),dim=2)
    dynamic.append(observed_change)
    packed=torch.stack([patch(v,5) for v in dynamic],dim=-2)
    strength=torch.stack([d.square().mean((2,3,4)).mean(1).sqrt() for d in dynamic],dim=-1)
    common,_=basis(bank([issued-centre,hist-centre],5))
    return packed,strength,common,scale


def direction_descriptor(direction,features,strength,common,scale):
    raw=patch(direction,5).double()
    v=remove([raw],common)[0].float()
    rms=local_rms(v)
    adequate=(rms>2e-7)&(rms>local_rms(raw).float()*1e-6)
    u=v/rms.clamp_min(2e-7).unsqueeze(-1)*adequate.unsqueeze(-1)
    aligned=(u.unsqueeze(-2)*features).unflatten(-1,(2,5,8,16)).mean((-4,-2,-1))
    shape=features.square().mean(-1).sqrt()
    t=torch.linspace(.125,.875,4,device=v.device,dtype=v.dtype).view(1,4,1,1,1)
    t=t.expand(*v.shape[:-1],1)
    u_log=scale.log().expand(*v.shape[:-1])[...,None].clamp(-12,4)
    levels=(strength/scale[:,0,0,0,None]).asinh()
    levels=levels[:,None,None,None].expand(*v.shape[:-1],levels.shape[-1])
    issue_shape=(shape/scale[...,None]).asinh()
    signed=(aligned/scale[...,None,None]).asinh().flatten(-2)
    ph = torch.cat((signed,issue_shape,levels,t,u_log,(rms/scale).log1p()[...,None]),dim=-1)
    return ph,u*scale.unsqueeze(-1)


def history_features(x,h,emp,ff,error):
    direction=relative_steps(h,x[:,:,-1:])
    args=context_fields(x,h,emp,ff,h,error)
    return direction_descriptor(direction,*args)


@torch.no_grad()
def directions(native,x,error):
    cond=(x-native.mean)/native.std
    choices=(expansion(error),generator(cond))
    live=[]
    calls=[]
    def step(_layer,args):
        calls.append(int(args[1][0]))
    registered=native.net.net.register_forward_pre_hook(step)
    try:
        for d in choices:
            calls.clear()
            q,j=jvp(native,cond,d)
            assert calls==list(STEPS)
            live.append((q,j))
    finally:
        registered.remove()
    assert torch.equal(live[0][0],live[1][0])
    return live[0][0],live[0][1],live[1][1]


def projection_stats(y,anchor,d):
    # Disjoint cells partition all velocity elements. Their sum is the exact
    # physical inner product governing squared error of a block scalar edit.
    r=patch(y-anchor,5)
    return torch.stack(((r*d).mean(-1),d.square().mean(-1)),dim=1)


def features(x,h,c,b,emp,ff,centres,error,align,tangent_null):
    result={}
    point=relative_steps(b,x[:,:,-1:])
    guides=dict(zip(ARMS,(align,shifted(align),tangent_null,point)))
    for name,anchor in centres.items():
        args=context_fields(x,anchor,b,h,c,error)
        for arm,v in guides.items():
            result[(name,arm)]=direction_descriptor(v,*args)
    result[(HISTORY,HISTORY_ARM)]=history_features(x,h,emp,ff,error)
    return result


def dependencies():
    import latent_tangent_probe
    import noise_span_probe
    import tangent_readout
    import state_data
    from flow import DynamicsDiffusion20
    return {
        Path(p).name:digest(Path(p)) for p in (
            __file__,latent_tangent_probe.__file__,noise_span_probe.__file__,
            tangent_readout.__file__,state_data.__file__,inspect.getfile(DynamicsDiffusion20))
    }
