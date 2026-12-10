"""Conditional residual memory learned from lawful paired short-backtest errors."""
import torch
from torch import nn
from torch.nn import functional as F

from fit_isolated_first import isolate
from ridge_data import SCALE

ARMS=("signed","shuffled","raw","no_hindcast","parallel")
CUTS=(4,6)
WIDTH=12
GRID=(8,16)


def pool(field):
    return F.avg_pool3d(field,(1,4,4))


@torch.no_grad()
def encode_history(x,rate,helper):
    assert x.shape[1:]==(2,20,32,64)
    h=(F.avg_pool2d(x.flatten(1,2),4)/SCALE).asinh()
    view=torch.where(rate[:,None,None,None,None].eq(1),x[:,:,1::2],x[:,:,-10:]).contiguous()
    support={k:[] for k in ARMS if k!="parallel"}
    for cut in CUTS:
        origin=view[:,:,cut-1:cut]
        prefix=view[:,:,:cut].contiguous()
        forecast=pool((helper.ff(prefix)[:,:,:4]-origin)/SCALE)
        truth=pool((view[:,:,cut:cut+4]-origin)/SCALE)
        difference=truth-forecast
        assert torch.isfinite(difference).all()
        trend=pool((origin-prefix[:,:,:1])/SCALE).expand_as(forecast[:,:,:3])
        move=truth.diff(dim=2)
        clock=(torch.arange(1,4,device=x.device,dtype=x.dtype)/4).view(1,1,3,1,1).expand(len(x),1,3,*GRID)
        timing=torch.full_like(clock,float(cut)/10)
        shared=(forecast[:,:,:3],forecast[:,:,1:],trend,move)
        z=torch.zeros_like(shared[0])
        competitors={"signed":((*shared,difference[:,:,:3],difference[:,:,1:]),(clock,timing)),
                     "shuffled":((*shared,difference[:,:,:3],difference[:,:,1:].roll(1,2)),(clock,timing)),
                     "raw":((*shared,truth[:,:,:3],truth[:,:,1:]),(clock,timing)),
                     "no_hindcast":((z,z,trend,move,truth[:,:,:3],truth[:,:,1:]),(clock,timing))}
        for name,(fields,stats) in competitors.items():
            token=torch.cat((torch.cat(fields,1).asinh(),*stats),1)
            support[name].append(token)
    values={k:torch.cat(v,2).contiguous() for k,v in support.items()}
    assert all(v.shape[1:]==(14,6,*GRID) for v in values.values())
    return h,values


class Transition(nn.Module):
    def __init__(self):
        super().__init__()
        self.direct=nn.Conv3d(16,WIDTH,3,padding=1)
        self.observed=nn.Conv2d(40,WIDTH,3,padding=1)
        self.pair=nn.Conv2d(14,WIDTH,3,padding=1)
        self.summary=nn.Conv2d(2*WIDTH,WIDTH,3,padding=1)
        self.init=nn.Conv2d(2*WIDTH,WIDTH,1)
        self.local=nn.Conv2d(WIDTH,WIDTH,3,padding=1)
        self.drive=nn.Conv3d(2*WIDTH,WIDTH,1)
        self.gate=nn.Conv3d(2*WIDTH,WIDTH,1)
        self.decode=nn.Conv3d(3*WIDTH,WIDTH,(1,3,3),padding=(0,1,1))
        self.head=nn.Conv3d(WIDTH,32,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,q,h,support,rate,parallel=False):
        n,_,t,y,x=q.shape
        observed=F.silu(self.observed(h))
        tokens=support.transpose(1,2).reshape(n*6,14,y,x)
        evidence=F.silu(self.pair(tokens)).reshape(n,6,WIDTH,y,x).mean(dim=1)
        local=F.silu(self.summary(torch.cat((observed,evidence),1)))
        instant=F.silu(self.direct(q))
        repeated=local.unsqueeze(2).expand(-1,-1,t,-1,-1)
        anchor=torch.tanh(self.init(torch.cat((local,instant.mean(2)),1)))
        values=torch.cat((instant,repeated),1)
        drive=self.drive(values)
        retention=torch.exp(-F.softplus(self.gate(values))*rate[:,None,None,None,None])
        if parallel:
            logits=torch.einsum("ncthw,ncshw->ntshw",instant,instant)*WIDTH**-.5
            mix=torch.einsum("ntshw,ncshw->ncthw",logits.softmax(2),drive)
            previous=(mix+anchor.unsqueeze(2)).transpose(1,2).reshape(n*t,WIDTH,y,x)
            moved=self.local(previous).reshape(n,t,WIDTH,y,x).transpose(1,2)
            state=torch.lerp(drive.tanh(),(moved+drive).tanh(),retention)
        else:
            z=anchor
            states=[]
            for u,r in zip(drive.unbind(2),retention.unbind(2)):
                z=torch.lerp(u.tanh(),(self.local(z)+u).tanh(),r)
                states.append(z)
            state=torch.stack(states,2)
        update=self.head(F.silu(self.decode(torch.cat((instant,repeated,state),1))))
        update=isolate(update)
        fine=F.pixel_shuffle(update.transpose(1,2).reshape(n*t,32,y,x),4)
        return fine.reshape(n,t,2,4*y,4*x).transpose(1,2)*SCALE,state
