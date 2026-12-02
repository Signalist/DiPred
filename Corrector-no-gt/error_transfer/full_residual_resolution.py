"""Learn a full residual by passing spatial states from whole windows to individual frames."""
import torch
from torch import nn
import torch.nn.functional as F


class TemporalResolution(nn.Module):
    spans = (20,10,5,1)

    def __init__(self,width,mode):
        super().__init__()
        if mode not in ("ordered","bag","independent"):
            raise ValueError(mode)
        self.mode = mode
        self.stages = nn.ModuleList([
            nn.Sequential(nn.Conv2d(3*width+2,width,1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1))
            for _ in self.spans])
        index = torch.arange(20,dtype=torch.float32)
        for span in self.spans:
            pos = (index.div(span,rounding_mode="floor")*span+(span-1)/2)/9.5-1
            self.register_buffer(f"lead{span}",torch.stack((pos,pos.square()),1).view(1,20,2,1,1))
            if span>1:
                lag = torch.arange(span,dtype=torch.float32)-(span-1)/2
                self.register_buffer(f"slope{span}",(lag/lag.square().mean().sqrt()).view(1,1,span,1,1,1))

    def statistics(self,field,span):
        if self.mode=="independent" or span==1:
            return field,field.roll(1,2)
        block = field.unflatten(1,(20//span,span))
        mu = block.mean(2)
        if self.mode=="ordered":
            second = (block*getattr(self,f"slope{span}")).mean(2)
        else:
            second = (block-mu.unsqueeze(2)).abs().mean(2)
        return mu.repeat_interleave(span,dim=1),second.repeat_interleave(span,dim=1)

    def forward(self,field,history):
        n,nt,_,h,w = field.shape
        state = history[:,None].expand(-1,nt,-1,-1,-1)
        for layer,span in zip(self.stages,self.spans):
            mean,second = self.statistics(field,span)
            lead = getattr(self,f"lead{span}").expand(n,-1,-1,h,w)
            joined = torch.cat((state,mean,second,lead),2).flatten(0,1)
            state = state+F.silu(layer(joined)).unflatten(0,(n,nt))
        return state.flatten(0,1)
