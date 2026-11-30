"""Two causal covariates: pattern motion and historical forecast displacement."""
import torch
from torch.nn import functional as F


def pool(v, size):
    return F.avg_pool2d(v,size,stride=1,padding=size//2,count_include_pad=False)


def shift(z,dx,dy):
    h,w=z.shape[-2:]
    padded=F.pad(z,(6,6,4,4))
    return padded[...,4-dy:4-dy+h,6-dx:6-dx+w]


def pattern_velocity(observed):
    lag=2
    a,b=observed[:,:,:-lag],observed[:,:,lag:]
    a=(a-a.mean(2,keepdim=True)).flatten(1,2)
    b=(b-b.mean(2,keepdim=True)).flatten(1,2)
    ea=a.square().mean(1,keepdim=True)
    eb=b.square().mean(1,keepdim=True)
    mask=torch.ones_like(ea)
    rows=[]
    for dy in range(-4,5):
        for dx in range(-6,7):
            valid=shift(mask,dx,dy)
            aa=pool(shift(ea,dx,dy),9)
            bb=pool(eb*valid,9)
            dot=pool((shift(a,dx,dy)*b).mean(1,keepdim=True),9)
            corr=dot/(aa*bb).clamp_min(1e-18).sqrt()
            support=pool(valid,9)>=.65
            rows.append(torch.where(support,corr-.002*(dx*dx+dy*dy),-3.))
    scores=torch.cat(rows,1)
    peak=scores.argmax(1,keepdim=True)
    iy=peak//13
    ix=peak%13
    center=scores.gather(1,peak)
    def refine(index,stride,limit):
        lo=scores.gather(1,(peak-stride).clamp(0,116))
        hi=scores.gather(1,(peak+stride).clamp(0,116))
        delta=.5*(lo-hi)/(lo-2*center+hi).clamp_max(-1e-6)
        return delta.clamp(-.5,.5)*((index>0)&(index<limit))
    vx=(ix-6+refine(ix,1,12))/lag
    vy=(iy-4+refine(iy,13,8))/lag
    return torch.cat((vx,vy),1)*(center>.1)


def transported(x,velocity):
    n,_,_,ny,nx=x.shape
    yy,xx=torch.meshgrid(torch.linspace(-1,1,ny,device=x.device),torch.linspace(-1,1,nx,device=x.device),indexing='ij')
    pos=torch.stack((xx,yy),-1)[None].expand(n,-1,-1,-1)
    scale=x.new_tensor([2/(nx-1),2/(ny-1)])
    mean=x.mean(2)
    fluct=x[:,:,-1]-mean
    flow=velocity*scale.view(1,2,1,1)
    out=[]
    for _ in range(20):
        speed=F.grid_sample(flow,pos,align_corners=True,padding_mode='border')
        pos=pos-speed.permute(0,2,3,1)
        moved=F.grid_sample(fluct,pos,align_corners=True,padding_mode='zeros')
        out.append(mean+moved)
    return torch.stack(out,2)


def tangents(native):
    fluct=native-native.mean(2,keepdim=True)
    dx,dy=torch.gradient(fluct,dim=(-1,-2))
    t=torch.arange(1,21,device=native.device,dtype=native.dtype)[None,None,:,None,None]/20
    return t*dx,t*dy


def displace(old,h,current):
    a,b=tangents(old)
    dot=lambda x,y:pool((x*y).mean((1,2))[:,None],7)
    aa,ab,bb=dot(a,a),dot(a,b),dot(b,b)
    ridge=.04*(aa+bb)+1e-9
    ah,bh=dot(a,h),dot(b,h)
    det=(aa+ridge)*(bb+ridge)-ab.square()
    u=((bb+ridge)*ah-ab*bh)/det
    v=((aa+ridge)*bh-ab*ah)/det
    c,d=tangents(current)
    # The tangent approximation is local; cap window-end shifts at 6 cells.
    return c*(6*torch.tanh(u/6))[:,:,None]+d*(6*torch.tanh(v/6))[:,:,None]


def fields(x,p,h):
    h=h.float()
    v=pattern_velocity(x)
    shift_field=transported(x,v)-p
    return dict(motion=shift_field,phase=displace(x-h,h,p),velocity=v)
