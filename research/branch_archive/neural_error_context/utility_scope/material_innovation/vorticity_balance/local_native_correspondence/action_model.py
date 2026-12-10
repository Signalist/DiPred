"""Joint free-field correction and identifiable signed motion in the issued forecast span."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from direction_utility import expand,tile
from episode_model import UNIT
from local_match import Matcher,merge

MODES=("action_point","action_sign","action_shuffled")


@dataclass
class ActionInput:
    packet: object
    native_direction: torch.Tensor

    def __len__(self):
        return len(self.packet)

    @property
    def anchor(self):
        return self.packet.anchor

    def view(self,ix,arm):
        q,f,g,place,e,_=self.packet.view(ix,arm)
        return q,f,g,place,e,self.native_direction[ix]


def combine(a,b):
    return ActionInput(merge(a.packet,b.packet),torch.cat((a.native_direction,b.native_direction)))


def project(delta,direction,energy):
    term=tile((delta.double()*direction.double()).mean(dim=1,keepdim=True))
    return direction * expand((term/energy.clamp_min(1e-12)).to(delta))


class ActionMatcher(Matcher):
    def __init__(self):
        super().__init__()
        self.action=nn.Sequential(nn.Conv3d(34,12,1),nn.SiLU(),nn.Conv3d(12,2,1))
        nn.init.zeros_(self.action[-1].weight)
        nn.init.zeros_(self.action[-1].bias)

    def forward(self,q,f,g,place,e,direction):
        visible=self.current(torch.cat((q,f),dim=1))
        prior,state,mix=self.retrieve(g,place,e,"patch_match",visible)
        features=torch.cat((visible,state,prior.permute(0,4,3,1,2),q[:,10:12],f[:,-2:]),dim=1)
        raw=self.decode(features)
        delta=UNIT*F.interpolate(raw,size=(20,32,64),mode="trilinear",align_corners=False)
        energy=tile(direction.double().square().mean(1,keepdim=True))
        outside=delta-project(delta,direction,energy)
        sign,radial=F.avg_pool3d(self.action(features),(4,2,2)).split(1,dim=1)
        coefficient=sign.tanh()*radial.sigmoid()
        along=direction*expand(coefficient)
        return along+outside,along,outside,sign,radial


def alignment(error,direction):
    return tile((error*direction).mean(1,keepdim=True))


def directional_loss(sign,actual,arm):
    true=(actual>0).to(sign)
    if arm=="action_shuffled":
        true=true.roll(3,dims=-1)
    power=actual.abs()
    each=F.binary_cross_entropy_with_logits(sign,true,reduction="none")
    return (each*power).sum()/power.sum().clamp_min(1e-8)
