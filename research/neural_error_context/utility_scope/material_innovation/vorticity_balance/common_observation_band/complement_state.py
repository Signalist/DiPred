"""Fine-grid neural correction in the orthogonal remainder of the observation band."""

import torch
from torch import nn
from torch.nn import functional as F

from band_geometry import lowpass
from band_state import gather_frames, match_norm
from local_context_operator import CUTS, SCALE

ARMS = ("high_signed","high_motion","high_history","full_history")


def complement(field, cutoff):
    work = field.to(torch.float64)
    return (work-lowpass(work,cutoff)).to(field.dtype)


def space_channels(value):
    n,c,t,h,w = value.shape
    return F.pixel_unshuffle(value.transpose(1,2).reshape(n*t,c,h,w),2).reshape(n,t,c*4,h//2,w//2).transpose(1,2)


@torch.no_grad()
def lawful_inputs(x,b,h,d,rate,cutoff,helper):
    if x.shape[1:] != (2,20,32,64) or not ((rate==1)|(rate==2)).all():
        raise ValueError("Expected the registered 20-frame physical observation and cadence")
    phase = 3-rate[:,None]
    begin = phase-1
    after = 2*phase-1
    assert torch.equal((begin+1)*rate[:,None],torch.full_like(phase,2))
    assert torch.equal((after+1)*rate[:,None],torch.full_like(phase,4))
    last = x[:,:,-1:]
    obs_step = last-gather_frames(x,19-phase)
    fields = torch.cat((d-last,b-d,h-d,last.expand_as(d),obs_step.expand_as(d)),dim=1)
    lead = torch.arange(1,21,device=x.device,dtype=x.dtype)[None]*rate[:,None]/20
    lead = lead[:,None,:,None,None].expand(-1,-1,-1,32,64)
    query = space_channels(torch.cat(((fields/SCALE).asinh(),lead),dim=1))
    signed, motion = [], []
    for cut in CUTS:
        forecast,_ = helper.forecasts(x[:,:,:cut].contiguous())
        observed = x[:,:,cut:cut+4]
        error = complement(observed-forecast,cutoff)
        left = gather_frames(error,begin)
        right = gather_frames(error,after)
        signed.append(torch.cat((left,right),dim=2))
        times = torch.cat((begin,after),dim=1)+cut
        move = gather_frames(x,times)-gather_frames(x,times-phase)
        motion.append(complement(move,cutoff))
    signed = torch.cat(signed,dim=2)
    motion = torch.cat(motion,dim=2)
    equal = match_norm(motion,signed)
    return query,signed,motion,equal


def support(armed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    q,e,m,magnitude = armed
    value = e if arm == "high_signed" else (magnitude if arm == "high_motion" else m)
    value = (value/SCALE).asinh()
    e0,e1 = value[:,:,::2],value[:,:,1::2]
    return q,space_channels(torch.cat((e0,e1,e1-e0),dim=1))


class ComplementState(nn.Module):
    def __init__(self, cutoff):
        super().__init__()
        self.cutoff = cutoff
        self.values = nn.Sequential(nn.Conv3d(24,16,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                    nn.Conv3d(16,12,1),nn.SiLU())
        self.query = nn.Sequential(nn.Conv3d(44,16,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                   nn.Conv3d(16,16,(5,1,1),padding=(4,0,0),dilation=(2,1,1)),nn.SiLU())
        self.output = nn.Sequential(nn.Conv3d(28,16,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(16,8,1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, cues, packet, *, full=False):
        state = self.values(packet).mean(2,keepdim=True)
        query = self.query(cues)[:,:,1:]
        z = self.output(torch.cat((query,state.expand(-1,-1,query.shape[2],-1,-1)),dim=1))
        n,c,t,h,w = z.shape
        fine = F.pixel_shuffle(z.transpose(1,2).reshape(n*t,c,h,w),2)
        field = fine.reshape(n,t,2,h*2,w*2).transpose(1,2)*SCALE
        if not full:
            field = complement(field,self.cutoff)
        return F.pad(field,(0,0,0,0,1,0)),state
