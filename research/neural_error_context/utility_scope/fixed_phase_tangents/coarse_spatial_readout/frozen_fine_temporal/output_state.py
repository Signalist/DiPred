"""Learned residual-state coupling with matched recurrent and independent controls."""

import torch
from torch import nn
from torch.nn import functional as F

from hidden_resolution import block_mean, grow

MODES=("physical_carry","latent_carry","physical_parallel")


def detail(x):
    return x-block_mean(x)


class OutputState(nn.Module):
    def __init__(self,width=12):
        super().__init__()
        self.spatial=nn.Conv3d(54,width,(1,3,3),padding=(0,1,1))
        self.window=nn.Linear(20,20,bias=False)
        self.transition=nn.Conv3d(2*width+2,width,(1,3,3),padding=(0,1,1))
        self.readout=nn.Conv3d(2*width,4,1)
        self.gate=nn.Conv3d(2*width,2,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def update(self,issued,prior,residual):
        hidden=self.transition(torch.cat((issued,prior,residual),1)).tanh()
        read=torch.cat((issued,hidden),1)
        direct,proposal=self.readout(read).split(2,1)
        stored=detail(torch.lerp(residual,detail(proposal),self.gate(read).sigmoid()))
        return hidden,stored,direct,proposal

    def forward(self,query,anchor,scale,mode):
        native=F.silu(self.spatial(query))
        legal=F.silu(native+self.window(native.movedim(2,-1)).movedim(-1,2))
        first=legal.mean(2,keepdim=True)
        initial=detail(self.readout(torch.cat((first,first),1))[:,2:])
        if mode=="physical_parallel":
            earlier=torch.cat((first,legal[:,:,:-1]),2)
            state_guess=detail(self.readout(torch.cat((earlier,first.expand_as(earlier)),1))[:,2:])
            state,residual,signal,_=self.update(legal,earlier,state_guess)
            correction=detail(signal)+residual
        elif mode in ("physical_carry","latent_carry"):
            hidden,stored=first,initial
            state_path,velocity_path=[],[]
            for current in legal.split(1,dim=2):
                hidden,stored,signal,innovation=self.update(current,hidden,stored)
                state_path.append(torch.cat((hidden,stored),1))
                velocity_path.append(detail(signal)+(stored if mode=="physical_carry" else detail(innovation)))
            state=torch.cat(state_path,2)
            correction=torch.cat(velocity_path,2)
        else:
            raise ValueError(f"Unknown output state mode {mode}")
        return anchor+grow(correction,2)*scale,state
