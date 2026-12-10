"""Read the orientation of observed lagged error covariance in a dynamic corrector."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from coupled_state import centered,inputs as point_features
from local_context_operator import SCALE

ARMS = ("covariance_oriented","covariance_reflected","covariance_spectrum","covariance_motion")


def local_average(z):
    return F.avg_pool2d(z,3,stride=1,padding=1,count_include_pad=False)


def products(x,y):
    values = torch.einsum("ncthw,ndthw->ncdhw",x,y)/x.shape[2]
    n,c,d,h,w = values.shape
    return local_average(values.reshape(n,c*d,h,w)).reshape(n,c,d,h,w).permute(0,3,4,1,2)


def inverse_scale(a):
    regularizer = 1e-5 + a.diagonal(dim1=-2,dim2=-1).mean(-1).mul(.02)
    matrix = a + torch.diag_embed(regularizer.unsqueeze(-1).expand(*regularizer.shape,2))
    values,frame = torch.linalg.eigh(matrix)
    assert values.min()>0
    return (frame*values.rsqrt().unsqueeze(-2))@frame.transpose(-1,-2),matrix


def moments(e,lag):
    n,c,t,h,w = e.shape
    cut = e.reshape(n,c,3,4,h,w)
    x = cut[:,:,:,:-lag].flatten(2,3)
    y = cut[:,:,:,lag:].flatten(2,3)
    mx,my = (local_average(v.mean(dim=2)).permute(0,2,3,1).unsqueeze(-1) for v in (x,y))
    cxx = products(x,x)-mx@mx.transpose(-1,-2)
    cyy = products(y,y)-my@my.transpose(-1,-2)
    cxy = products(x,y)-mx@my.transpose(-1,-2)
    wx,left = inverse_scale(cxx)
    wy,right = inverse_scale(cyy)
    covariance = wx@cxy@wy
    return covariance,left,right


@torch.no_grad()
def covariances(e,m,rate):
    source = [moments(e.double(),k) for k in (1,2)]
    mover = [moments(m.double(),k)[0] for k in (1,2)]
    choose = rate.eq(1).view(-1,1,1,1,1)
    native = source[0]
    physical = tuple(torch.where(choose,b,a) for a,b in zip(*source))
    motion = (mover[0],torch.where(choose,mover[1],mover[0]))
    channels = {k:[] for k in ARMS}
    diagnostics = []
    reflect = e.new_tensor([[1.,-1.],[-1.,1.]])
    for (cross,pre,post),move in zip((native,physical),motion):
        eig = torch.linalg.svdvals(cross)
        u,_,vh = torch.linalg.svd(move,full_matrices=False)
        alternatives = (cross,cross*reflect,torch.diag_embed(eig),(u*eig.unsqueeze(-2))@vh)
        pre_power = pre.diagonal(dim1=-2,dim2=-1).log()
        post_power = post.diagonal(dim1=-2,dim2=-1).log()
        for arm,matrix in zip(ARMS,alternatives):
            same = torch.linalg.svdvals(matrix)
            torch.testing.assert_close(same,eig,atol=1e-10,rtol=1e-10)
            feature = torch.cat((pre_power,post_power,matrix.flatten(-2)),dim=-1).permute(0,3,1,2)
            channels[arm].append(feature.to(e.dtype))
        diagnostics.append(dict(spectral_max=eig.amax().item(),spectral_min=eig.amin().item(),
                                reflected_delta=(alternatives[1]-cross).square().mean().sqrt().item(),
                                motion_delta=(alternatives[-1]-cross).square().mean().sqrt().item()))
    return {k:torch.cat(v,dim=1) for k,v in channels.items()},diagnostics


def prepare(part,fixed):
    observed,e,m,future,rate=point_features(part,fixed)
    per_arm,checks = covariances(e,m,rate)
    return observed,e,future,per_arm,checks


class LagReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.support = nn.Sequential(nn.Conv3d(12,10,3,padding=1),nn.SiLU(),nn.Conv3d(10,8,1))
        self.query = nn.Sequential(nn.Conv3d(14,16,3,padding=1),nn.SiLU(),
                                   nn.Conv3d(16,16,(3,1,1),padding=(4,0,0),dilation=(4,1,1)),nn.SiLU())
        self.address = nn.Conv3d(16,8,1)
        self.cross = nn.Sequential(nn.Conv2d(16,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,8,1))
        self.decode = nn.Sequential(nn.Conv3d(32,16,3,padding=1),nn.SiLU(),nn.Conv3d(16,2,1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self,example,errors,future,rel):
        support = self.support(torch.cat((example,errors),dim=1))
        q = self.query(future)
        w = torch.einsum("ncthw,ncshw->ntshw",self.address(q),support)/math.sqrt(support.shape[1])
        state = torch.einsum("ntshw,ncshw->ncthw",w.softmax(dim=2),support)
        c = self.cross(rel).unsqueeze(2).expand_as(state)
        decoded = self.decode(torch.cat((q,state,c),dim=1))
        d = centered(decoded.double(),dim=2).to(decoded)
        d = F.interpolate(d,size=(20,32,64),mode="trilinear",align_corners=True)*SCALE
        return centered(d.double(),dim=2).to(d),state,c
