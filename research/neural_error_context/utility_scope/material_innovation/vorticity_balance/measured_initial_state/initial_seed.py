"""Predict an initial velocity residual from the observed boundary and issued forecast."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from local_context_operator import SCALE,pool
from probe_first_frame import mismatched
from regime_data import HISTORY

MODES = ("seed_signed","seed_mispaired","seed_motion","seed_blank","seed_axes","seed_history_query")


def features(part,x,fixed,seed):
    a,e,_,q=part["features"]
    b,h=part["refs"]["native"],part["refs"][HISTORY]
    u=x[:,:,-1]
    fixed1=fixed[:,:,0]
    motion=u-x[:,:,-2]
    cur=part["c"][:,:,0]
    components = (u,x[:,:,-2]-u,x[:,:,-4]-u,x[:,:,-8]-u,
                  fixed1-u,fixed[:,:,1]-fixed1,h[:,:,0]-u,b[:,:,0]-h[:,:,0],
                  b[:,:,1]-b[:,:,0]-h[:,:,1]+h[:,:,0],cur-fixed1,
                  (b[:,:,:4]-h[:,:,:4]).mean(dim=2),motion)
    clock = q[:,10:11,0].mean(dim=(2,3),keepdim=True).expand(-1,-1,32,64)
    common = torch.cat(((torch.cat(components,dim=1)/SCALE).asinh(),clock),dim=1)
    axes=torch.stack((u-fixed1,b[:,:,0]-h[:,:,0],motion,fixed[:,:,1]-fixed1),dim=1)/SCALE
    return common,a,e,mismatched(e,seed),part["motion"],axes


class SeedReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Sequential(nn.Conv2d(25,16,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(16,16,3,padding=1),nn.SiLU())
        self.lookup=nn.Conv2d(16,8,1)
        self.keys=nn.Sequential(nn.Conv3d(10,12,3,padding=1),nn.SiLU(),nn.Conv3d(12,8,1))
        self.values=nn.Conv3d(2,8,(1,3,3),padding=(0,1,1),bias=False)
        self.out=nn.Sequential(nn.Conv2d(24,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,4,1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self,common,a,e,mismatched_e,motion,axes,mode):
        if mode=="seed_mispaired":
            e=mismatched_e
        elif mode=="seed_motion":
            e=motion
        elif mode=="seed_blank":
            e=torch.zeros_like(e)
        elif mode=="seed_history_query":
            nothing=torch.zeros_like(common[:,14:18])
            common=torch.cat((common[:,:14],nothing,common[:,18:20],nothing[:,:2],common[:,22:]),dim=1)
        elif mode not in MODES:
            raise ValueError(mode)
        s=self.first(common)
        v=self.lookup(F.avg_pool2d(s,4))
        key=self.keys(torch.cat((a,e),dim=1))
        weights=(v.unsqueeze(2)*key).sum(dim=1,keepdim=True)/math.sqrt(key.shape[1])
        local=(weights.softmax(dim=2)*self.values(e)).sum(dim=2)
        ctx=F.interpolate(local,size=s.shape[-2:],mode="bilinear",align_corners=True)
        raw=self.out(torch.cat((s,ctx),dim=1))
        if mode=="seed_axes":
            update=(raw.unsqueeze(2)*axes).sum(dim=1)
        else:
            a,b=raw.chunk(2,dim=1)
            update=(a+b)/math.sqrt(2)
        return update*SCALE,local
