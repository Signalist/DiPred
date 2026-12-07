"""Learn a signed, spatially resolved residual state with local damped rotations."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from ridge_data import SCALE

ARMS=("k4","k1","parallel","rotate_input","history")
GRID=(8,16)
PAIRS=6
CHANNELS=2*PAIRS
QUERY=16


def spin(x,cos,sin):
    first,second=x.chunk(2,dim=1)
    return torch.cat((cos*first-sin*second,sin*first+cos*second),1)


def carry(x,coeff,proposal):
    return torch.lerp(proposal,x,torch.cat((coeff,coeff),1))


def translate_state(past,proposal,ca,sa,keep,mode):
    if mode=="rotate_input":
        return carry(past,keep,spin(proposal,ca,sa))
    return carry(spin(past,ca,sa),keep,proposal)


class RotatingState(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Conv3d(QUERY,16,3,padding=1)
        self.observe=nn.Conv2d(64,CHANNELS,3,padding=1)
        self.initial=nn.Conv2d(CHANNELS+16,4*CHANNELS,1)
        self.proposal=nn.Conv3d(16+CHANNELS,CHANNELS,1)
        self.dynamics=nn.Conv3d(16+CHANNELS,2*PAIRS,1)
        self.weights=nn.Conv3d(16+CHANNELS,4,1)
        self.mix=nn.Parameter(torch.zeros(PAIRS,1,3,3))
        self.output=nn.Conv3d(16+2*CHANNELS,16,(1,3,3),padding=(0,1,1))
        self.head=nn.Conv3d(16,32,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.dynamics.weight)
        nn.init.constant_(self.dynamics.bias[:PAIRS],0.)
        nn.init.constant_(self.dynamics.bias[PAIRS:],-1.4)
        with torch.no_grad():
            self.mix[:,:,1,1]=2

    def spatial_weights(self):
        s=self.mix.flatten(2).softmax(2).reshape_as(self.mix)
        return torch.cat((s,s),0)

    def smooth(self,z,kernel):
        z=F.pad(z,(1,1,1,1),mode="replicate")
        return F.conv2d(z,kernel,groups=CHANNELS)

    def coefficients(self,raw,rate):
        angle,decay=raw.chunk(2,1)
        dt=rate[:,None,None,None,None].to(raw)
        omega=(math.pi*.5)*angle.tanh()*dt
        rho=(-F.softplus(decay)*dt).exp()
        return omega,rho

    def parallel(self,proposal,init,logits,kernel,cos,sin,rho):
        n,_,t,h,w=proposal.shape
        geometry=(torch.arange(t,device=logits.device,dtype=logits.dtype)+1)/t
        differences=geometry[:,None]-geometry[None,:]
        score=torch.einsum("ncthw,ncshw->ntshw",logits,logits)*.25
        score=score-2*differences.abs()[None,:,:,None,None]
        mixing=torch.cat((score,torch.zeros_like(score[:,:,:1])),2).softmax(2)
        proposals=torch.cat((proposal,init.mean(1).unsqueeze(2)),2)
        reference=torch.einsum("ntshw,ncshw->ncthw",mixing,proposals)
        latent=self.smooth(reference.transpose(1,2).reshape(n*t,CHANNELS,h,w),kernel)
        latent=latent.reshape(n,t,CHANNELS,h,w).transpose(1,2)
        return carry(spin(latent,cos,sin),rho,proposal)

    def roll(self,proposal,init,logits,kernel,cos,sin,rho,mode,intervention):
        memory=list(init.unbind(1))
        previous=memory[-1]
        frozen=memory.copy()
        weights=logits.softmax(1).unbind(2)
        states=[]
        for p,w,c,s,r in zip(proposal.unbind(2),weights,cos.unbind(2),sin.unbind(2),rho.unbind(2)):
            if intervention=="reset":
                pool=(torch.stack(frozen,1)*w.unsqueeze(2)).sum(1)
            elif mode=="k1":
                pool=previous
            else:
                pool=(torch.stack(memory,1)*w.unsqueeze(2)).sum(1)
            mixed=self.smooth(pool,kernel)
            previous=translate_state(mixed,p,c,s,r,mode)
            states.append(previous)
            memory=[*memory[1:],previous]
        return torch.stack(states,dim=2)

    def forward(self,q,history,rate,mode,intervention=None):
        x=F.silu(self.query(q))
        observed=F.silu(self.observe(history))
        initialization=self.initial(torch.cat((observed,x.mean(2)),1)).tanh()
        initialization=initialization.unflatten(1,(4,CHANNELS))
        obs=observed.unsqueeze(2).expand(-1,-1,x.shape[2],-1,-1)
        f=torch.cat((x,obs),1)
        proposal=self.proposal(f).tanh()
        logits=self.weights(f)
        omega,rho=self.coefficients(self.dynamics(f),rate)
        phase=torch.zeros_like(omega) if intervention=="no_rotation" else omega
        if intervention=="opposite":
            phase=-phase
        cs,sn=phase.cos(),phase.sin()
        kernel=self.spatial_weights()
        if mode=="parallel":
            state=self.parallel(proposal,initialization,logits,kernel,cs,sn,rho)
        else:
            state=self.roll(proposal,initialization,logits,kernel,cs,sn,rho,mode,intervention)
        d=self.head(F.silu(self.output(torch.cat((x,obs,state),1))))
        n,c,t,h,w=d.shape
        fine=F.pixel_shuffle(d.transpose(1,2).reshape(n*t,c,h,w),4)
        fine=fine.reshape(n,t,2,h*4,w*4).transpose(1,2)
        return (fine-fine.mean(2,keepdim=True))*SCALE,state,omega,rho
