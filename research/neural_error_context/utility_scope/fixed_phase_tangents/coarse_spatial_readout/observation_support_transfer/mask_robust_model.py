"""Mask-conditioned field corrector and separate reproducible source-only input stress."""

import torch
from torch import nn
from torch.nn import functional as F

from local_corrector import assemble, expand, pool


MODES=("clean_control","random_gaps","gaps_and_visibility")


@torch.no_grad()
def source_corruption(x,seed):
    """Produce artificial missing observation geometry independently of all velocity labels."""
    n,_,frames,h,w=x.shape
    gen=torch.Generator(device="cpu").manual_seed(seed)
    points=torch.rand((n,6),generator=gen).to(x.device,x.dtype)
    grid_y=torch.arange(h,device=x.device,dtype=x.dtype)[None,None,:,None]
    grid_x=torch.arange(w,device=x.device,dtype=x.dtype)[None,None,None,:]
    k=torch.linspace(-1,1,frames,device=x.device,dtype=x.dtype)[None,:,None,None]
    c_y=(.2+.6*points[:,0])*h
    c_x=(.16+.68*points[:,1])*w
    v_y=2*(points[:,2]-.5)
    v_x=4*(points[:,3]-.5)
    r_y=1.8+2.4*points[:,4]
    r_x=2.4+3*points[:,5]
    def v(a):
        return a[:,None,None,None]
    occlusion=((grid_y-v(c_y)-k*v(v_y))/v(r_y)).square()
    occlusion=occlusion+((grid_x-v(c_x)-k*v(v_x))/v(r_x)).square()
    present=occlusion>1
    x_first=x.transpose(1,2).flatten(0,1).contiguous()
    true=present.flatten(0,1)[:,None]
    available=true.clone()
    value=x_first.clone()
    kernel=x_first.new_ones((2,1,3,3))
    for _ in range(3):
        count=F.conv2d(available.float(),kernel[:1],padding=1)
        neighbor=F.conv2d(value*available,kernel,padding=1,groups=2)/count.clamp_min(1)
        use=(count>0)&~available
        value=torch.where(use,neighbor,value)
        available|=use
    assert torch.equal(value[true.expand_as(value)],x_first[true.expand_as(x_first)])
    return value.reshape(n,frames,2,h,w).transpose(1,2).contiguous(),present


@torch.no_grad()
def derive(x,b,h,a,rate,valid):
    obs=x
    common=torch.where(rate.eq(1)[:,None,None,None,None],obs[:,:,1::2],obs[:,:,-10:])
    empty=obs.new_zeros((len(obs),8,1,*obs.shape[-2:]))
    q=assemble(obs,b,h,a,rate,(common,empty))
    aggregate=valid.float().mean(1,keepdim=True)[:,None]
    current=valid.float()[:,-1:][:,None]
    visible=torch.cat((pool(aggregate),pool(current)),dim=1)
    q.update(visibility=visible.expand(-1,-1,20,-1,-1))
    q.pop("backtest")
    q.pop("history")
    return q


class MaskResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv3d(18,16,3,padding=1),nn.SiLU(),
                                   nn.Conv3d(16,16,3,padding=1),nn.SiLU())
        self.predict=nn.Conv3d(16,3,1)
        nn.init.zeros_(self.predict.weight)
        nn.init.zeros_(self.predict.bias)

    def forward(self,query,anchor,scale,visibility):
        q=torch.cat((query,visibility),dim=1)
        u=self.predict(self.encoder(q))
        delta=expand(u[:,:2])*(2*expand(u[:,2:].sigmoid()))*scale
        return anchor+delta


def set_visibility(p,mode):
    if mode=="gaps_and_visibility":
        return p
    return {**p,"visibility":torch.ones_like(p["visibility"])}
