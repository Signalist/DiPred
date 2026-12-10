"""A continuous slow field and a separately testable observed boundary state."""

from dataclasses import dataclass,replace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from block_data import BLOCK,BLOCKS,blocks,project
from build_relative_source import encode
from context_data import MOTION,SIGNED
from fit_shear_transfer import features
from probe_smooth_lift import smooth_directions
from replay_relative_endpoints import read_model
from state_head import BlockHead,Packet,pack

MODES = {"signed_parallel":(False,SIGNED,False),"signed_recurrent":(True,SIGNED,False),
         "motion_parallel":(False,MOTION,False),"boundary_parallel":(False,SIGNED,True),
         "boundary_motion":(False,MOTION,True),"history_query_parallel":(False,SIGNED,False)}
PILOT = ("signed_parallel","signed_recurrent","motion_parallel","boundary_parallel")


@dataclass
class ContinuousPacket:
    features: Packet
    anchor: torch.Tensor
    temporal: torch.Tensor
    span: torch.Tensor
    raw_difference: torch.Tensor


@torch.no_grad()
def legal_selector(rows,fields,points,anchor):
    model,names,mean,scale = read_model("signed")
    values = []
    for ii in np.array_split(np.arange(len(rows)),max(1,(len(rows)+47)//48)):
        r = rows.iloc[ii]
        f = {k:v[ii] for k,v in fields.items() if k!="y"}
        h,n = (x[ii].cuda() for x in points)
        summary,_ = features("aligned",f,r,anchor)
        z = pd.DataFrame(encode(f["x"],summary,n,h))
        x = torch.from_numpy(z[names].to_numpy(dtype=np.float32))
        values.append(model(((x-mean)/scale).tanh()).flatten())
    c = torch.cat(values).cuda()
    h,n = (v.cuda() for v in points)
    return h+c[:,None,None,None,None]*(n-h),c


@torch.no_grad()
def prepare(rows,fields,points,alpha,anchor):
    p = pack(rows,fields,points,alpha)
    frozen,w = legal_selector(rows,fields,points,anchor)
    d = (points[1]-points[0]).cuda()
    span = []
    for t in d.split(32):
        basis,q = smooth_directions(t)
        span.append(q.float())
    return ContinuousPacket(p,frozen,basis.float(),torch.cat(span),d),w


@torch.no_grad()
def replace_query(p,rows,fields,points,alpha):
    h = pack(rows,fields,points,alpha,history_query=True)
    assert torch.equal(h.anchor,p.features.anchor) and torch.equal(h.unit,p.features.unit)
    for k in p.features.phase.support:
        assert torch.equal(h.phase.support[k],p.features.phase.support[k])
    return replace(p,features=h)


def lift(means,time,span):
    integrate = time.view(BLOCKS,BLOCK,BLOCKS-1).sum(1)
    coefficients = torch.einsum("kf,bckhw->bcfhw",integrate,means)
    projection = torch.einsum("bncfhw,bcfhw->bn",span,coefficients)
    coefficients = coefficients-torch.einsum("bn,bncfhw->bcfhw",projection,span)
    v = torch.einsum("tf,bcfhw->bcthw",time,coefficients)
    return v-v.mean(2,keepdim=True)


class ContinuousHead(BlockHead):
    def decode_velocity(self,latent,scale,shape):
        out = self.decode(latent)
        n,c,t,h,w = out.shape
        uv = F.pixel_shuffle(out.transpose(1,2).reshape(n*t,c,h,w),2)
        uv = F.interpolate(uv,size=shape,mode="bilinear",align_corners=False)
        return uv.reshape(n,t,2,*shape).transpose(1,2)*scale

    def initial(self,p,idx,support,boundary):
        scale = p.phase.scale[idx,:,0]
        observed = F.avg_pool3d(p.x[idx,:,-2:],(1,4,4))/scale[:,:,None]
        x = observed.asinh().flatten(1,2)
        if boundary:
            x = torch.cat((observed[:,:,-1].asinh(),support[:,:,-1]),dim=1)
        return self.initialize(x).tanh()

    def forward(self,p,idx,mode):
        recurrent,key,boundary = MODES[mode]
        features = p.features
        s = features.phase
        support = s.support[key][idx]
        query = self.query(torch.cat((s.shared[idx],s.phase[key][idx],features.difference[idx]),1))
        local_support = self.context(query,support)
        block_query = (query+local_support).unflatten(2,(BLOCKS,BLOCK)).mean(3)
        past = [self.initial(features,idx,support,boundary)]
        states = []
        for field in block_query.unbind(2):
            previous = past[-1] if recurrent else self.read_prefix(field,past)
            joint = torch.cat((field,previous),1)
            g = self.gate(joint).sigmoid()
            state = (1-g)*previous+g*self.transition(joint).tanh()
            states.append(state)
            past.append(state if recurrent else field)
        spatial_state = torch.stack(states,2)
        wanted = tuple(p.anchor.shape[-2:])
        sf = s.scale[idx]
        high = torch.cat((query,local_support,spatial_state.repeat_interleave(BLOCK,2)),1)
        high = project(self.decode_velocity(high,sf,wanted),features.unit[idx])
        means = self.decode_velocity(torch.cat((spatial_state,spatial_state,spatial_state),1),sf,wanted)
        low = lift(means,p.temporal,p.span[idx])
        delta = high+low
        return p.anchor[idx]+delta,delta,spatial_state,low


@torch.inference_mode()
def issue(model,p,arm):
    ix = torch.arange(len(p.anchor),device=p.anchor.device)
    pieces = [model(p,i,arm) for i in ix.split(12)]
    return tuple(torch.cat([piece[k].cpu() for piece in pieces]) for k in (0,1,3))
