"""Learn an orthogonal free correction and a matched directional action."""
from torch import nn
import torch
from torch.nn import functional as F

from episode_model import UNIT
from stage_geometry import SOURCES,coefficients,grid,reconstruct

ARMS=(*SOURCES,"stage_free")


class DirectionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.visible=nn.Sequential(nn.Conv3d(20,16,3,padding=1),nn.SiLU(),
                                   nn.Conv3d(16,16,(3,1,1),padding=(1,0,0)),nn.SiLU())
        self.observed=nn.Sequential(nn.Conv3d(14,14,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(14,12,1))
        self.query=nn.Conv3d(16,4,1)
        self.local=nn.Sequential(nn.Conv3d(30,20,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                 nn.Conv3d(20,16,(3,1,1),padding=(1,0,0)),nn.SiLU())
        self.weight=nn.Conv3d(16,3,1)
        self.free=nn.Sequential(nn.Conv3d(19,18,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(18,2,1))
        for layer in (self.free[-1],self.weight):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,query,basic,support,error,axes,arm):
        point=self.visible(torch.cat((query,basic),dim=1))
        shared=self.observed(torch.cat((support,error.asinh()),dim=1))
        keys,values=shared.split((4,8),dim=1)
        attention=(torch.einsum("ncthw,ncshw->ntshw",self.query(point),keys)*.5).softmax(dim=2)
        motion=torch.einsum("ntshw,ncshw->ncthw",attention,values)
        vectors=torch.cat(tuple(grid(a) for a in axes.unbind(dim=-1)),dim=1)
        hidden=self.local(torch.cat((point,motion,vectors),dim=1))
        ratio=F.avg_pool3d(self.weight(hidden),(4,2,2)).tanh()
        late=F.interpolate(ratio,size=hidden.shape[2:],mode="nearest")
        field=self.free(torch.cat((hidden,late),dim=1))
        unconstrained=UNIT*F.interpolate(field,size=(20,32,64),mode="trilinear",align_corners=False)
        if arm=="stage_free":
            return unconstrained,torch.zeros_like(unconstrained),unconstrained,ratio
        action=reconstruct(axes,ratio.permute(0,2,3,4,1)*UNIT)
        outside=unconstrained-reconstruct(axes,coefficients(axes,unconstrained))
        return action+outside,action,outside,ratio
