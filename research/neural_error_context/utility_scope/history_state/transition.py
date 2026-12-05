"""Shared causal spatial state transition. A real prefix of any length >= 2 can initialise it."""
from local_paths import torch
from torch import nn
from operator_net import scale


class HistoryTransition(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        self.frame=nn.Sequential(nn.Conv2d(4,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,1))
        self.memory_time=nn.Parameter(torch.linspace(-2,3,width))
        self.init=nn.Sequential(nn.Conv2d(width+6,width,3,padding=1),nn.SiLU())
        self.step=nn.Sequential(nn.Conv2d(width+4,width,3,padding=1),nn.SiLU(),
                                nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.next=nn.Conv2d(width,width+2,1)
        nn.init.zeros_(self.next.weight);nn.init.zeros_(self.next.bias)

    def forward(self,x,horizon):
        if x.size(2)<2 or horizon<1:raise ValueError('minimum history 2 and horizon 1')
        mean,sd=scale(x)
        f=(x-mean)/sd
        changes=torch.cat((torch.zeros_like(f[:,:,:1]),f.diff(dim=2)),2)
        frames=torch.cat((f.asinh(),changes.asinh()),1).transpose(1,2)
        z=self.frame(frames.flatten(0,1)).unflatten(0,(len(x),x.size(2)))
        age=torch.arange(1-x.size(2),1,device=x.device,dtype=x.dtype)
        memory=(age[:,None]*torch.nn.functional.softplus(self.memory_time)[None,:]).softmax(0)
        observed=(z*memory[None,:,:,None,None]).sum(1)
        pos=f[:,:,-1];velocity=changes[:,:,-1];rawscale=(sd[:,:,0]/.02).log().clamp(-12,8)
        hidden=self.init(torch.cat((observed,pos.asinh(),velocity.asinh(),rawscale),1))
        issued=[]
        for _ in range(horizon):
            signals=self.step(torch.cat((hidden,pos.asinh(),velocity.asinh()),1))
            update=self.next(signals).float()
            hidden=(hidden+update[:,2:]).tanh()
            velocity=update[:,:2];pos=pos+velocity
            issued.append(mean[:,:,0]+sd[:,:,0]*pos)
        return torch.stack(issued,2)
