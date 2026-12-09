"""Spatial-envelope state with a complete coarse/detail velocity decoder."""

import torch
from torch import nn


ARMS = {
    "signed_recurrent": ("signed", True, False),
    "signed_nonrecurrent": ("signed", False, False),
    "shifted_recurrent": ("shifted", True, False),
    "empty_recurrent": ("empty", True, False),
    "history_nonrecurrent": ("signed", False, True),
}


def haar(x):
    a,b,c,d = (x[...,i::2,j::2] for i,j in ((0,0),(0,1),(1,0),(1,1)))
    return torch.cat(((a+b+c+d)*.5,(a-b+c-d)*.5,(a+b-c-d)*.5,(a-b-c+d)*.5),dim=1)


def inverse_haar(c):
    lo,x,y,xy=c.chunk(4,dim=1)
    a=(lo+x+y+xy)*.5
    b=(lo-x+y-xy)*.5
    d=(lo-x-y+xy)*.5
    e=(lo+x-y-xy)*.5
    upper=torch.stack((a,b),dim=-1).flatten(-2)
    lower=torch.stack((e,d),dim=-1).flatten(-2)
    return torch.stack((upper,lower),dim=-2).flatten(-3,-2)


class SpatialCell(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.spatial=nn.Conv2d(width,width,3,padding=1,groups=width)
        self.gates=nn.Conv2d(width*2,width*2,1)
        self.mix=nn.Conv2d(width*2,width,1)

    def forward(self,feature,state):
        local=self.spatial(state)
        reset,write=self.gates(torch.cat((feature,local),dim=1)).sigmoid().chunk(2,dim=1)
        proposal=self.mix(torch.cat((feature,reset*local),dim=1)).tanh()
        return state+(proposal-state)*write


class SpatialCorrector(nn.Module):
    def __init__(self,width=16,channels=82):
        super().__init__()
        self.spatial=nn.Sequential(nn.Conv3d(channels,width,(1,3,3),padding=(0,1,1)),
                                   nn.SiLU(),nn.Conv3d(width,width,3,padding=1),nn.SiLU())
        self.initial=nn.Conv2d(width,width,1)
        self.cell=SpatialCell(width)
        self.read=nn.Conv3d(2*width,8,(1,3,3),padding=(0,1,1))
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)

    def forward(self,q,scale,recurrent):
        f=self.spatial(q)
        nt=f.shape[2]
        start=self.initial(f.mean(2)).tanh()
        prefix=torch.cat((start[:,:,None],f),dim=2)[:,:,:nt].cumsum(2)
        prefix=prefix/torch.arange(1,nt+1,device=f.device,dtype=f.dtype)[None,None,:,None,None]
        if recurrent:
            state=start
            states=[]
            for t in range(nt):
                state=self.cell(f[:,:,t],state+prefix[:,:,t])
                states.append(state)
            states=torch.stack(states,dim=2)
        else:
            def collapse(x):
                return x.transpose(1,2).reshape(-1,x.shape[1],*x.shape[-2:])
            states=self.cell(collapse(f),collapse(start[:,:,None]+prefix))
            states=states.reshape(len(f),nt,*states.shape[1:]).transpose(1,2)
        return inverse_haar(self.read(torch.cat((states,f),dim=1)))*scale,states
