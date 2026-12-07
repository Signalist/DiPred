"""Spatial prediction using signed measured support and physical lead coordinates."""
import torch
from torch import nn
from torch.nn import functional as F

from ridge_data import SCALE


class ClockReadout(nn.Module):
    def __init__(self):
        super().__init__()
        width=8
        self.query=nn.Conv3d(18,width,3,padding=1)
        self.key=nn.Conv3d(8,width,1)
        self.value=nn.Conv3d(2,width,1)
        self.timing=nn.Sequential(nn.Linear(4,8),nn.SiLU(),nn.Linear(8,1))
        self.local=nn.Conv3d(2*width,width,3,padding=1)
        self.head=nn.Conv3d(width,2,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,z,k,e,clock,rate):
        q=F.silu(self.query(z))
        keys=self.key(k)
        v=self.value(e)
        future=(.02*rate[:,None].to(q)*torch.arange(1,21,device=q.device)).unsqueeze(2)
        relative=clock[:,None,:,0]
        save_age=clock[:,None,:,1].expand(-1,20,-1)
        t,lead=torch.broadcast_tensors(future,relative)
        position=torch.stack((t,lead,t-lead,save_age),dim=-1)*4
        timing=self.timing(position).squeeze(-1)
        matching=torch.einsum("ncthw,ncshw->ntshw",q,keys)*(8**-.5)
        weights=(matching+timing[:,:,:,None,None]).softmax(dim=2)
        state=torch.einsum("ntshw,ncshw->ncthw",weights,v)
        d=self.head(q+F.silu(self.local(torch.cat((q,state),dim=1))))
        d=F.interpolate(d,(20,32,64),mode="trilinear",align_corners=False)*SCALE
        return d-d.mean(2,keepdim=True),state,weights
