"""Local observed flow coordinates for a learned velocity residual reader."""
import torch
from torch import nn
from torch.nn import functional as F

SCALE=.10
FLOOR=.020
ARMS=("world_signed","local_scalar_signed","flow_signed","flow_magnitude","flow_mismatch")
CUTS=(8,12,16)


def coarse(x):
    return F.avg_pool3d(x,(1,4,4))


def observed_scale(x,rates):
    common = torch.where(rates[:,None,None,None,None].eq(1),x[:,:,1::2],x[:,:,-10:])
    local = coarse(common)
    mean = local.mean(dim=2,keepdim=True)
    n = mean.square().sum(1,keepdim=True).sqrt()
    base = torch.cat((torch.ones_like(n),torch.zeros_like(n)),dim=1)
    orientation = torch.where(n>1e-6,mean/n.clamp_min(1e-6),base)
    changes = rotate(local.diff(dim=2),orientation)
    spread = (changes.square().mean(dim=2,keepdim=True)+FLOOR**2).sqrt()
    scalar = spread.square().mean(dim=1,keepdim=True).sqrt().expand_as(spread)
    return orientation,spread,scalar


def rotate(v, orientation):
    u,w = v[:, :1],v[:,1:]
    a,b = orientation[:, :1],orientation[:,1:]
    return torch.cat((a*u+b*w,a*w-b*u),dim=1)


def invert(v, orientation):
    a,b=orientation[:, :1],orientation[:,1:]
    return rotate(v,torch.cat((a,-b),dim=1))


def coordinate(orient, spread, scalar, arm):
    if arm.startswith("flow_"):
        return orient,spread
    axis = torch.cat((torch.ones_like(orient[:, :1]),torch.zeros_like(orient[:, :1])),dim=1)
    if arm=="local_scalar_signed":
        return axis,scalar
    return axis,torch.full_like(spread,SCALE)


def change_units(x,axis,scale):
    return (rotate(coarse(x),axis)/scale).asinh()


def covariates(prefix, prediction, alternative, axis, scale):
    edge=prefix[:,:,-1:]
    d=prediction-edge
    motion=(edge-prefix[:,:,-5:-4]).expand_as(prediction)
    step=torch.diff(prediction,prepend=edge,dim=2)
    return torch.cat([change_units(v,axis,scale) for v in (d,prediction-alternative,step,motion)],dim=1)


def clock(rates, field, offset=0):
    p = torch.arange(1,field.shape[2]+1,device=field.device,dtype=field.dtype)[None,None,:,None,None]
    rates = rates.to(field).view(-1,1,1,1,1)
    time = p*rates/20
    age = torch.full_like(time,offset/20)
    return torch.cat((time,age),dim=1).expand(-1,-1,-1,*field.shape[-2:])


@torch.no_grad()
def support_raw(x, helper):
    out = []
    for cut in CUTS:
        past=x[:,:,:cut].contiguous()
        prediction, alternatives=helper.forecasts(past)
        e=x[:,:,cut:cut+4]-prediction
        out.append((prediction,alternatives[:,:,0],e))
    return tuple(out)


@torch.no_grad()
def inputs(x, center, history, native, rates, raw, arm):
    orientation, spread, scalar = observed_scale(x,rates)
    axis, s = coordinate(orientation,spread,scalar,arm)
    key, value = [],[]
    for cut, (c,p,e) in zip(CUTS,raw):
        q=covariates(x[:,:,:cut],c,p,axis,s)
        key.append(torch.cat((q,clock(rates,q,20-cut)),dim=1))
        value.append(change_units(e,axis,s))
    q = covariates(x,center,history,axis,s)
    original_common = torch.cat(((scalar/SCALE).log(),orientation),dim=1)
    fixed = torch.cat((q,change_units(native-center,axis,s),clock(rates,q),
                       original_common.expand(-1,-1,q.shape[2],-1,-1)),dim=1)
    e = torch.cat(value,dim=2)
    if arm=="flow_magnitude":
        e=e.abs()
    elif arm=="flow_mismatch":
        e=e.roll(4,dims=2)
    return torch.cat(key,dim=2),e,fixed,axis,s


class FrameReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = nn.Conv3d(10,12,3,padding=1)
        self.query = nn.Conv3d(16,12,3,padding=1)
        self.key = nn.Conv3d(12,8,1)
        self.local = nn.Conv3d(12,8,1)
        self.support_value = nn.Conv3d(2,8,1,bias=False)
        self.response = nn.Conv3d(20,12,3,padding=1)
        self.delta = nn.Conv3d(12,2,1,bias=False)
        nn.init.zeros_(self.delta.weight)

    def forward(self,past,error,future,axis,scale):
        k = self.key(F.silu(self.history(past)))
        q = F.silu(self.query(future))
        scores = torch.einsum("ncthw,ncshw->ntshw",self.local(q),k)*(8**-.5)
        weights = scores.softmax(dim=2)
        v = torch.einsum("ntshw,ncshw->ncthw",weights,self.support_value(error))
        active = F.silu(self.response(torch.cat((q,v),dim=1)))
        neutral = F.silu(self.response(torch.cat((q,torch.zeros_like(v)),dim=1)))
        d=self.delta(active-neutral)
        physical=invert(d*scale,axis)
        return F.interpolate(physical,size=(20,32,64),mode="trilinear",align_corners=True),v
