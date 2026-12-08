"""Non-recurrent correction with independent mean and dynamic readouts."""

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 16


class PhaseHead(nn.Module):
    def __init__(self,feature_width):
        super().__init__()
        self.fields = nn.Sequential(nn.Conv3d(feature_width+2,WIDTH,3,padding=1),nn.SiLU(),
                                    nn.Conv3d(WIDTH,WIDTH,(3,1,1),padding=(1,0,0)),nn.SiLU())
        self.query = nn.Conv3d(WIDTH,WIDTH,1)
        self.keys = nn.Conv3d(3,WIDTH,(1,3,3),padding=(0,1,1))
        self.values = nn.Conv3d(3,WIDTH,(1,3,3),padding=(0,1,1))
        self.estimate = nn.Sequential(nn.Conv3d(2*WIDTH,WIDTH,3,padding=1),nn.SiLU())
        self.mean_head = nn.Conv3d(WIDTH,8,1)
        self.dynamic_head = nn.Conv3d(WIDTH,8,1)
        for head in (self.mean_head,self.dynamic_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self,scope,index,arm):
        field = self.fields(torch.cat((scope.shared[index],scope.phase[arm][index]),dim=1))
        e = scope.support[arm][index]
        age = torch.arange(-3,1,device=e.device,dtype=e.dtype)[None,None,:,None,None]/4
        memory = torch.cat((e,age.expand_as(e[:,:1])),dim=1)
        weights = torch.einsum("ncthw,ncshw->ntshw",self.query(field),self.keys(memory))
        attention = (weights/(WIDTH**.5)).softmax(dim=2)
        state = torch.einsum("ntshw,ncshw->ncthw",attention,self.values(memory))
        latent = self.estimate(torch.cat((field,state),dim=1))
        displacement = self.dynamic_head(latent)
        level = self.mean_head(latent.mean(2,keepdim=True))
        velocity = level+(displacement-displacement.mean(2,keepdim=True))
        n,c,t,h,w = velocity.shape
        coded = F.pixel_shuffle(velocity.transpose(1,2).reshape(n*t,c,h,w),2)
        up = F.interpolate(coded,size=scope.anchor.shape[-2:],mode="bilinear",align_corners=False)
        delta = up.reshape(n,t,2,*scope.anchor.shape[-2:]).transpose(1,2)*scope.scale[index]
        return scope.anchor[index]+delta,delta,state,attention


@torch.inference_mode()
def predict(model,scope,arm,index=None):
    i = torch.arange(len(scope.anchor),device=scope.anchor.device) if index is None else index
    result = [model(scope,part,arm)[0] for part in i.split(12)]
    return torch.cat(result)
