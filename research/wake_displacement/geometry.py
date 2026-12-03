"""Four-region finite spatial displacement and per-channel gain on the same field."""
import torch
from torch.nn import functional as F
from pathlib import Path
from fit_state import WEIGHTS,device,load_split,normalize,restored
from state_data import UNIT,pack,unpack,dump

ROOT=Path(__file__).resolve().parent
ROLES=('fit','source_selection','development','historical')
GRID=tuple((i,j) for i in range(-2,3) for j in range(-2,3))

def split(x):
    n,c,t,h,w=x.shape
    return x.reshape(n,c,t,2,h//2,2,w//2).permute(0,2,3,5,1,4,6)

def unsplit(x):
    n,t,_,_,c,h,w=x.shape
    return x.permute(0,4,1,2,5,3,6).reshape(n,c,t,2*h,2*w)

def shift(x,dx,dy):
    # Positive displacement of the pattern is to the right/down in array indices.
    xx=(torch.arange(x.shape[-1],device=x.device)-dx).clamp(0,x.shape[-1]-1)
    yy=(torch.arange(x.shape[-2],device=x.device)-dy).clamp(0,x.shape[-2]-1)
    return x.index_select(-1,xx).index_select(-2,yy)

def correction(field,q,mode):
    # q is [N,T,2,2,2]; unit interval spans +/-2 pixels or +/-1 gain.
    if mode=='gain':
        return unsplit(split(field)*q[...,None,None])
    if mode=='add':
        return unsplit((UNIT*q[...,None,None]).expand_as(split(field)))
    if mode!='shift':raise ValueError(mode)
    n,c,t,h,w=field.shape
    displacement=q.repeat_interleave(h//2,2).repeat_interleave(w//2,3)*2
    xx=(torch.arange(w,device=q.device)-displacement[...,0]).clamp(0,w-1)
    yy=(torch.arange(h,device=q.device)[:,None]-displacement[...,1]).clamp(0,h-1)
    # NaN displacements must propagate via the interpolation weights, without
    # casting NaN to an invalid gather index and aborting other trajectories.
    ix,iy=xx.nan_to_num(nan=0.).long(),yy.nan_to_num(nan=0.).long()
    flat=field.transpose(1,2).reshape(n*t,c,h*w)
    def at(x,y):
        index=(y*w+x).reshape(n*t,1,h*w).expand(-1,c,-1)
        return flat.gather(-1,index).reshape(n,t,c,h,w)
    fx,fy=(xx-ix).unsqueeze(2),(yy-iy).unsqueeze(2)
    jx,jy=(ix+1).clamp_max(w-1),(iy+1).clamp_max(h-1)
    low=at(ix,iy)*(1-fx)+at(jx,iy)*fx
    high=at(ix,jy)*(1-fx)+at(jx,jy)*fx
    return (low*(1-fy)+high*fy).transpose(1,2)-field

def baselines():
    device()
    stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    return stats,restored('direct_long',42),restored('simple_fit',42)

@torch.no_grad()
def panel(role,models):
    stats,direct,simple=models
    data=load_split(role)
    x,b,y=(data[k].cuda() for k in ('x','b','y'))
    f=normalize(data,stats)
    def prediction(m):
        return b+UNIT*torch.cat([unpack(m(v)[0]) for v in f.split(12)])
    return dict(rows=data['rows'],f=f,field=b-x.mean(2,keepdim=True),b=b,y=y,
                direct=prediction(direct),simple=prediction(simple))
