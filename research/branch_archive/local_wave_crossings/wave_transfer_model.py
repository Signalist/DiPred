"""Read out frozen short-wave predictions using real future-velocity supervision."""
import torch
from torch import nn
from wave_model import UNIT

def inputs(x,b,v,w,arm):
    m=x.mean(2,keepdim=True)
    local_mean=x[:,:,-8:].mean(2,keepdim=True)
    extra=(w-local_mean)/UNIT
    if arm=='amplitude':
        extra=extra.abs()
    if arm=='history':
        extra=torch.zeros_like(extra)
    return torch.cat([m.squeeze(2)/.1,((x-m)/UNIT).flatten(1,2),((b-m)/UNIT).flatten(1,2),
                      ((v-b)/UNIT).flatten(1,2),extra.flatten(1,2)],1)

class Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(146,32,1),nn.SiLU(),
                                  nn.Conv2d(32,32,3,padding=1,padding_mode='replicate'),nn.SiLU(),
                                  nn.Conv2d(32,40,1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
    def forward(self,z):
        return UNIT*self.layers(z).reshape(len(z),2,20,32,64)
