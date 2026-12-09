"""Discrete forecast-path control for a spatial corrective state."""

import torch
from torch import nn

from field_query_layout import HISTORY, LAST, NATIVE, physical_bands
from spatial_model import SpatialCorrector, inverse_haar


MODES=("native_path","history_path","shifted_path","parallel_path")


def increments(query,mode):
    low=physical_bands(query)[:,0]
    last=low[:,LAST,:,0:1]
    native=torch.diff(torch.cat((last,low[:,NATIVE]),dim=2),dim=2)
    history=torch.diff(torch.cat((last,low[:,HISTORY]),dim=2),dim=2)
    if mode=="history_path":
        target=native.square().mean((1,2,3,4),keepdim=True).sqrt()
        source=history.square().mean((1,2,3,4),keepdim=True).sqrt()
        native=history*(target/source.clamp_min(1e-6))
    if mode=="shifted_path":
        h,w=native.shape[-2:]
        native=native.roll((max(1,h//4),max(1,w//2)),dims=(-2,-1))
    cadence=query[:,81:82]
    return (native/cadence.clamp_min(.5)).contiguous()


class PathCorrector(SpatialCorrector):
    def __init__(self,mode,width=16):
        super().__init__(width=width)
        assert mode in MODES
        self.mode=mode
        self.control=nn.Conv3d(2,width,1,bias=False)
        self.drive=nn.Conv2d(2*width,width,1)

    def step(self,f,z,driver):
        evolved=self.cell(f,z)
        gain=self.drive(torch.cat((evolved,f),dim=1)).tanh()
        return evolved+gain*driver

    def forward(self,query,scale,recurrent=True):
        f=self.spatial(query)
        n=f.shape[2]
        start=self.initial(f.mean(2)).tanh()
        pre=torch.cat((start[:,:,None],f),dim=2)[:,:,:n].cumsum(2)
        pre=pre/torch.arange(1,n+1,device=f.device,dtype=f.dtype)[None,None,:,None,None]
        driver=self.control(increments(query,self.mode))
        if self.mode=="parallel_path":
            def flatten(x):
                return x.transpose(1,2).reshape(-1,x.shape[1],*x.shape[-2:])
            z=self.step(flatten(f),flatten(start[:,:,None]+pre),flatten(driver))
            state=z.reshape(len(f),n,*z.shape[1:]).transpose(1,2)
        else:
            z=start
            out=[]
            for i in range(n):
                z=self.step(f[:,:,i],z+pre[:,:,i],driver[:,:,i])
                out.append(z)
            state=torch.stack(out,dim=2)
        correction=inverse_haar(self.read(torch.cat((state,f),dim=1)))*scale
        return correction,state
