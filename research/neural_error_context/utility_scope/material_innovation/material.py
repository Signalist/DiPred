"""Matched spatial readouts for transport and generation of residual state."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from kinematics_data import local_fit

HERE = Path(__file__).resolve().parent
OUT = HERE / "screen"
ANCHOR = "simple_refit"
HISTORY = "strong_state_history"
ARMS = ("native_material","native_parallel","native_fixed","history_material","wrong_time","motion_context",
        "history_standalone")
HISTORY_ARMS = ("history_material","history_standalone")
WIDTH = 20
CONTEXT = 70
QUERY = 11


def pack_history(x,e):
    """Return legal features and observation-derived motion in pixels per physical frame."""
    assert tuple(x.shape[1:]) == (2,20,32,64) and e.shape[2] == 12
    last = x[:,:,-1:]
    unit = (x-x.mean(2,keepdim=True)).square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(5e-5)
    s_ref = last.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(5e-5)
    displacement, confidence, _ = local_fit(x[:,:,-5:].contiguous())
    geom = F.interpolate(displacement.permute(0,3,1,2),(32,64),mode="bilinear",align_corners=False)
    confidence = F.interpolate(confidence[:,None],(32,64),mode="bilinear",align_corners=False)
    sx = ((x-last)/unit).asinh().flatten(1,2)
    base = ((last/s_ref).asinh().squeeze(2),geom,confidence,
            (unit.log()+5).clamp(-6,6).flatten(1,2).expand(-1,-1,32,64))
    tail = (e/unit).asinh().flatten(1,2)
    f = torch.cat((sx,*base,tail),dim=1)
    assert f.shape[1] == CONTEXT
    return f,geom,unit


def causal_errors(x):
    return x[:,:,8:20]-x[:,:,7:19]


def construct_query(x,q,h,unit):
    last = x[:,:,-1:]
    dq = q-torch.cat((last,q[:,:,:-1]),dim=2)
    dh = h-torch.cat((last,h[:,:,:-1]),dim=2)
    lead = torch.linspace(.05,1.,20,device=x.device,dtype=x.dtype).view(1,1,20,1,1).expand(len(x),1,-1,32,64)
    return torch.cat((torch.cat((q-last,h-last,q-h,dq,dh),dim=1).div(unit).asinh(),lead),dim=1)


def raw_fields(arm,x,b,h,proxy,e):
    if arm=="wrong_time":
        # Keep the candidate's physical mean and all innovation frames.
        b = h+(b-h).unflatten(2,(4,5)).flip(3).flatten(2,3)
    if arm in HISTORY_ARMS:
        b = proxy
    if arm=="motion_context":
        e = causal_errors(x)
    ctx,geom,scale = pack_history(x,e)
    return ctx,construct_query(x,b,h,scale),geom,scale


def pull_grid(displacement,steps=None):
    """Characteristic coordinates on the hidden grid; displacement uses original-grid pixels."""
    n,_,height,width = displacement.shape
    displacement = F.avg_pool2d(displacement,2)
    ht,wt = displacement.shape[-2:]
    m = displacement.new_tensor([2/(width-1),2/(height-1)])
    delta = displacement.movedim(1,-1)*m
    y,x = torch.meshgrid(torch.linspace(-1,1,ht,device=displacement.device),
                         torch.linspace(-1,1,wt,device=displacement.device),indexing="ij")
    grid = torch.stack((x,y),dim=-1)[None]
    if steps is None:
        return grid-delta
    return (grid[:,None]-steps[None,:,None,None,None]*delta[:,None]).reshape(n*len(steps),ht,wt,2)


def pull(state,grid):
    return F.grid_sample(state.float(),grid,mode="bilinear",padding_mode="border",align_corners=True)


class Innovation(nn.Module):
    def __init__(self,width=WIDTH):
        super().__init__()
        self.history = nn.Conv2d(CONTEXT,width,3,padding=1)
        self.sequence = nn.Conv2d(QUERY*20,width,1)
        self.frame = nn.Conv2d(QUERY,width,3,padding=1)
        self.state = nn.Conv2d(2*width,2*width,3,padding=1)
        self.direct = nn.Conv2d(QUERY+width,width,3,padding=1)
        self.out = nn.Conv2d(width,2,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def step(self,last,feature):
        candidate,reserve = self.state(torch.cat((last,feature),dim=1)).float().chunk(2,dim=1)
        gain = reserve.sigmoid()
        updated = gain*last+(1-gain)*candidate.tanh()
        return updated,updated-last

    def forward(self,ctx,query,geom,mode):
        n,c,t,h,w = query.shape
        assert c==QUERY and t==20
        small = F.avg_pool2d(query.flatten(1,2),2)
        common = self.sequence(small)
        init = (self.history(F.avg_pool2d(ctx,2))+common).float().tanh()
        hl,wl=init.shape[-2:]
        small = small.unflatten(1,(c,t)).transpose(1,2).reshape(n*t,c,hl,wl)
        f = self.frame(small).unflatten(0,(n,t))
        f = F.silu(f+common[:,None])
        if mode=="native_parallel":
            lead = torch.arange(1,t+1,device=query.device,dtype=torch.float32)
            grid = pull_grid(geom,lead)
            base = pull(init.repeat_interleave(t,0),grid)
            z,source = self.step(base,f.flatten(0,1))
        else:
            z,source = [], []
            pred = init
            grid = None if mode=="native_fixed" else pull_grid(geom)
            for ft in f.unbind(1):
                carry = pred if grid is None else pull(pred,grid)
                pred,forcing = self.step(carry,ft)
                z.append(pred)
                source.append(forcing)
            z = torch.stack(z,dim=1).flatten(0,1)
            source = torch.stack(source,dim=1).flatten(0,1)
        spatial = F.interpolate(z,(h,w),mode="bilinear",align_corners=False)
        current = query.transpose(1,2).reshape(n*t,c,h,w)
        endpoint = self.out(F.silu(self.direct(torch.cat((current,spatial),dim=1)))).float()
        return endpoint.unflatten(0,(n,t)).transpose(1,2),z,source
