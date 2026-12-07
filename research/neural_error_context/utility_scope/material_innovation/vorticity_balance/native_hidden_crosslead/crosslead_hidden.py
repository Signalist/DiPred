"""Matched spatial state readout with distinct denoise-stage and physical-lead coordinates."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from band_geometry import dct_matrix
from local_context_operator import SCALE, pool
from regime_data import HISTORY

ARMS=("final_fields","clean_fields","hidden_aligned","hidden_mismatch","hidden_parallel")


def fields_for(panel, captured):
    p=panel.data
    x=p["x"]
    _,drive,local,_,_,_=panel.features()
    local=local.unsqueeze(2).expand(-1,-1,drive.shape[2],-1,-1)
    base=torch.cat((drive,local),dim=1)
    last=pool(x[:,:,-1:]).unsqueeze(1)
    native=pool(p["refs"]["native"])
    point=pool(panel.direct)
    history=pool(p["refs"][HISTORY])
    fixed=torch.stack((history,point,native,pool(panel.base())),dim=1)
    steps,hidden=captured
    clean=torch.cat((steps[:,:3],native.unsqueeze(1)),dim=1)
    final,staged=(((q-last)/SCALE).asinh() for q in (fixed,clean))
    return base,final,staged,hidden


def visible_state(steps):
    weights=dct_matrix(20,steps.device,steps.dtype)[:16]
    field=torch.einsum("kt,nscthw->nsckhw",weights,steps)
    return field.flatten(2,3).transpose(1,2).contiguous()


def normalize(source, columns=(1,2,3)):
    averages=[]
    for j in columns:
        value=source[j]
        m=value.mean((0,3,4),keepdim=True)
        s=(value-m).square().mean((0,3,4),keepdim=True).sqrt().clamp_min(.02)
        assert torch.isfinite(s).all()
        averages.append((m,s))
    return tuple(averages)


def indexed_fields(fields):
    q,early,clean,hidden=fields
    return q,visible_state(early),visible_state(clean),hidden


def direction_matched(value, reference):
    wanted=reference.square().sum(1,keepdim=True).sqrt()
    length=value.square().sum(1,keepdim=True).sqrt()
    adjusted=value*(wanted/length.clamp_min(1e-9))
    return adjusted


def model_inputs(fields, scales, mismatch=None):
    q,final,clean,hidden=fields
    qf=torch.cat((q,final.flatten(1,2)),dim=1)
    qc=torch.cat((q,clean.flatten(1,2)),dim=1)
    def scaled(value,axis):
        m,s=scales[axis]
        return ((value-m)/s).asinh()
    a=scaled(visible_state(final),0)
    b=scaled(visible_state(clean),1)
    c=scaled(hidden,2)
    d=c if mismatch is None else direction_matched(c[mismatch],c)
    return dict(final_fields=(qf,a),clean_fields=(qc,b),hidden_aligned=(qc,c),
                hidden_mismatch=(qc,d),hidden_parallel=(qc,c))


class HiddenCrosslead(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Conv3d(32,16,3,padding=1),nn.SiLU(),
                                   nn.Conv3d(16,16,(3,1,1),padding=(4,0,0),dilation=(4,1,1)),nn.SiLU())
        self.packet=nn.Sequential(nn.Conv3d(34,18,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                  nn.Conv3d(18,20,1))
        self.lookup=nn.Conv3d(16,8,1)
        self.origin=nn.Conv2d(12,12,3,padding=1)
        self.transition=nn.Conv2d(40,24,3,padding=1)
        self.direct=nn.Conv3d(16,2,1)
        self.decode=nn.Sequential(nn.Conv3d(40,14,1),nn.SiLU(),nn.Conv3d(14,2,1,bias=False))
        for layer in (self.direct,self.decode[-1]):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def advance(self, live, retrieved, state):
        candidate,update=self.transition(torch.cat((live,retrieved,state),dim=1)).chunk(2,dim=1)
        return torch.lerp(state,candidate.tanh(),update.sigmoid())

    def forward(self, query, packet, *, parallel=False, erase=False, stop=False):
        stage=packet.new_tensor([1.,2/3,1/3,0.])[None,None,:,None,None].expand_as(packet[:,:1])
        space=torch.cat((packet,stage,stage.square()),dim=1)
        keys,values=self.packet(space).split((8,12),dim=1)
        q=self.context(query)
        affinity=torch.einsum("ncthw,ncshw->ntshw",self.lookup(q),keys)/math.sqrt(keys.shape[1])
        active=torch.einsum("ntshw,nvshw->nvthw",affinity.softmax(2),values)
        first=self.origin(active[:,:,0]).tanh()
        live=q[:,:,1:]
        retrieved=active[:,:,1:]
        if parallel:
            n,c,t,h,w=live.shape
            flat=lambda x:x.transpose(1,2).reshape(n*t,x.shape[1],h,w)
            state=self.advance(flat(live),flat(retrieved),first.repeat_interleave(t,dim=0))
            state=state.reshape(n,t,-1,h,w).transpose(1,2)
        else:
            history=[]
            previous=first
            for current,error in zip(live.unbind(2),retrieved.unbind(2)):
                previous=self.advance(current,error,previous)
                history.append(previous)
                if stop:
                    previous=previous.detach()
            state=torch.stack(history,dim=2)
        base=self.direct(live)
        inactive=torch.zeros_like(retrieved),torch.zeros_like(state)
        neutral=self.decode(torch.cat((live,*inactive),dim=1))
        directed=self.decode(torch.cat((live,retrieved,state),dim=1))-neutral
        if erase:
            directed=torch.zeros_like(directed)

        def velocity(value):
            up=F.interpolate(value,size=(19,32,64),mode="trilinear",align_corners=True)
            return SCALE*F.pad(up,(0,0,0,0,1,0))

        return velocity(base+directed),state,velocity(directed)
