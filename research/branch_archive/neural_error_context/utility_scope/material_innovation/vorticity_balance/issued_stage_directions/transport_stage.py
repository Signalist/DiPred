"""Transport a predicted directional action across actual physical lead blocks."""
import torch
from torch import nn
from torch.nn import functional as F

from episode_model import UNIT
from stage_direction_head import DirectionHead
from stage_geometry import DIM,coefficients,grid,reconstruct

MODES=("transported_stage","transported_wrong","transported_parallel","transported_history")


def radial(z):
    return z/(1+z.square().sum(dim=-1,keepdim=True)).sqrt()


def next_coordinates(axes,arm):
    coords=(axes[:,1:].mT@axes[:,:-1])/DIM
    return coords[...,[2,0,1]] if arm=="transported_wrong" else coords


def propagate(candidate,gate,coords,arm,reset=False):
    current=radial(candidate[:,0])
    past=[current]
    for k in range(1,candidate.shape[1]):
        prop=radial(candidate[:,k-1]) if arm=="transported_parallel" else past[-1]
        mapped=(coords[:,k-1]@prop.unsqueeze(-1)).squeeze(-1)
        mixed=candidate[:,k] if reset else candidate[:,k]+gate[:,k]*mapped
        past.append(radial(mixed))
    return torch.stack(past,dim=1)


class TransportDirection(DirectionHead):
    def __init__(self):
        super().__init__()
        self.gate=nn.Conv3d(16,1,1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self,query,basic,support,error,axes,arm,reset=False):
        point=self.visible(torch.cat((query,basic),dim=1))
        shared=self.observed(torch.cat((support,error.asinh()),dim=1))
        keys,values=shared.split((4,8),dim=1)
        attention=(torch.einsum("ncthw,ncshw->ntshw",self.query(point),keys)*.5).softmax(dim=2)
        obs=torch.einsum("ntshw,ncshw->ncthw",attention,values)
        direction=torch.cat(tuple(grid(u) for u in axes.unbind(dim=-1)),dim=1)
        hidden=self.local(torch.cat((point,obs,direction),dim=1))
        proposal=F.avg_pool3d(self.weight(hidden),(4,2,2)).permute(0,2,3,4,1)
        clock_gate=F.avg_pool3d(self.gate(hidden),(4,2,2)).permute(0,2,3,4,1).sigmoid()
        states=propagate(proposal,clock_gate,next_coordinates(axes,arm),arm,reset=reset)
        carried=F.interpolate(states.permute(0,4,1,2,3),size=hidden.shape[2:],mode="nearest")
        field=UNIT*F.interpolate(self.free(torch.cat((hidden,carried),dim=1)),size=(20,32,64),
                                 mode="trilinear",align_corners=False)
        along=reconstruct(axes,states*UNIT)
        free=field-reconstruct(axes,coefficients(axes,field))
        return along+free,along,free,states
