"""Increment heads. The backbone is called once. Time indices in this module are physical leads."""
import math
import torch
from torch import nn


def time_sample(field, offset, order=None):
    n,c,t,ny,nx=field.shape
    if order is not None:
        field=field.index_select(2,order)
    coords=(torch.arange(t,device=field.device).view(1,1,t,1,1)+offset).clamp(0,t-1)
    lower=coords.floor().long().expand(n,c,t,ny,nx)
    alpha=coords-coords.floor()
    val=field.gather(2,lower)*(1-alpha)+field.gather(2,(lower+1).clamp(max=t-1))*alpha
    return val if order is None else val.index_select(2,order.argsort())


def space_sample(image, dx, dy):
    n,c,_,ny,nx=image.shape
    t=dx.size(2)
    x=(torch.arange(nx,device=image.device).view(1,1,1,1,nx)+dx).clamp(0,nx-1)
    y=(torch.arange(ny,device=image.device).view(1,1,1,ny,1)+dy).clamp(0,ny-1)
    x0,y0=x.floor().long(),y.floor().long()
    x1,y1=(x0+1).clamp(max=nx-1),(y0+1).clamp(max=ny-1)
    a,b=x-x0,y-y0
    def pick(xi,yi):
        idx=(yi*nx+xi).expand(n,c,t,ny,nx).reshape(n,c,-1)
        return image.reshape(n,c,-1).gather(2,idx).reshape(n,c,t,ny,nx)
    return ((1-a)*(1-b)*pick(x0,y0)+a*(1-b)*pick(x1,y0)+
            (1-a)*b*pick(x0,y1)+a*b*pick(x1,y1))


class Mechanism(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.history=nn.Sequential(nn.Conv2d(40,8,1),nn.SiLU(),nn.Conv2d(8,8,3,padding=1),nn.SiLU())
        self.local=nn.Sequential(nn.Conv3d(15,10,3,padding=1),nn.SiLU(),
                                 nn.Conv3d(10,10,3,padding=1),nn.SiLU())
        width={"direct":2,"gain":4,"time":6,"scrambled":6,"time_only":4,
               "transport":6,"old_anchor":6,"stationary":4,"transport_only":4}[kind]
        self.out=nn.Conv3d(10,width,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("order",torch.randperm(20,generator=torch.Generator().manual_seed(812)))

    def forward(self,h,b,f,mu,sd):
        x=(h-mu)/sd
        n,c,t,ny,nx=h.shape
        ctx=self.history(x.reshape(n,c*t,ny,nx)).unsqueeze(2).expand(-1,-1,t,-1,-1)
        anomaly=h-h.mean(2,keepdim=True)
        last=anomaly[:,:,-1:].expand_as(h)
        wave=f-f.mean(2,keepdim=True)
        lead=torch.linspace(-1,1,t,device=h.device).view(1,1,t,1,1).expand(n,1,-1,ny,nx)
        features=torch.cat([ctx,(b-mu)/sd,wave/.02,last/.02,lead],dim=1)
        features=features.contiguous(memory_format=torch.channels_last_3d)
        out=self.out(self.local(features))
        if self.kind.endswith("_only"):
            direct=torch.zeros_like(f)
        else:
            direct=.02*out[:,:2]
            out=out[:,2:]
        if self.kind=="direct":
            return direct,torch.zeros_like(f)
        if self.kind in ("time","scrambled","gain","time_only"):
            coeff=out.mean(2,keepdim=True)
            gain=3*torch.sigmoid(coeff[:,:2]-math.log(2))
            if self.kind=="gain":
                return direct,(gain-1)*wave
            shifted=time_sample(wave,2*coeff[:,2:].tanh(),self.order if self.kind=="scrambled" else None)
            shifted=shifted-shifted.mean(2,keepdim=True)
            return direct,gain*shifted-wave
        src=anomaly[:,:,:1] if self.kind=="old_anchor" else anomaly[:,:,-1:]
        if self.kind=="stationary":
            return direct,2*out[:,:2].tanh()*src
        moved=space_sample(src,2*out[:,2:3].tanh(),2*out[:,3:4].tanh())
        return direct,2*out[:,:2].tanh()*moved
