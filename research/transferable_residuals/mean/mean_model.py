"""Shared-shape architectures for direct regression and anchored conditional flow."""
import math
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'residual_campaign'))
from budget_lib import WidthVelocity,torch
from torch import nn
from torch.nn import functional as F

class LocationShape(WidthVelocity):
    def __init__(self,arm):
        super().__init__(72)
        self.arm=arm
        if arm.startswith('joint'):
            self.location_out=nn.Conv2d(72,40,1)
            nn.init.zeros_(self.location_out.weight)
            nn.init.zeros_(self.location_out.bias)
    def features(self,xt,t,context):
        phase=math.pi*t
        embed=torch.stack((t,phase.cos(),phase.sin(),(2*phase).cos(),(2*phase).sin()),1)
        h=self.state(xt.flatten(1,2))+self.time(embed)[:,:,None,None]+context
        local=self.local(h)
        coarse=F.interpolate(self.coarse(local),size=h.shape[-2:],mode='bilinear',align_corners=False)
        return F.silu(h+coarse)+local
    def encode(self,z,s):
        if self.arm.endswith('_noscale') or self.arm.startswith('cf_'):
            return self.condition(torch.cat([z,torch.zeros_like(s.flatten(1,2))],1))
        return super().encode(z,s)
    def location(self,z,s,context=None):
        if context is None:
            context=self.encode(z,s)
        if self.arm.startswith('endpoint'):
            zeros=torch.zeros_like(s)
            t=z.new_zeros(len(z))
            return s*self.adjustment(zeros,t,context)
        state=z[:,82:122].reshape_as(s)
        t=z.new_full((len(z),),.5) if (self.arm.endswith('_noscale') or self.arm.startswith('cf_')) else torch.sigmoid((s/.02).log().mean((1,2,3,4)))
        h=self.features(state,t,context)
        head=self.location_out if self.arm.startswith('joint') else self.out
        return (s if self.arm in ("sout","sout_std") else .02)*head(h).reshape_as(s)
    def adjustment(self,xt,t,context):
        return self.out(self.features(xt,t,context)).reshape_as(xt)

def checkpoint(arm,seed,step):
    return HERE/f'{arm}_{seed}_{step}.pt'
def restore(arm,seed=42,step='selected'):
    path=checkpoint(arm,seed,step)
    if not path.exists() and (arm,seed,step)==('standard',42,2250):
        path=checkpoint(arm,seed,'selected')
    weight=torch.load(path,map_location='cuda')
    if step!='selected' and weight['step']!=int(step):
        raise ValueError(f"Requested {step} but found {weight['step']} in {path}")
    net=LocationShape(arm).cuda().eval().requires_grad_(False)
    net.load_state_dict(weight['weights'])
    return net
