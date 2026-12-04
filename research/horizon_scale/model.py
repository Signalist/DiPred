"""Patchwise spatial residual encoder with causal attention over all issued blocks."""
import math
import torch
from torch import nn
from research.corrector_simple_baseline.model import SimpleCorrector
from .data import OUT,CFG,read_json

P=4
D=2*20*P*P


def patches(x):
    n,t,c,f,h,w=x.shape
    return x.reshape(n,t,c,f,h//P,P,w//P,P).permute(0,1,4,6,2,3,5,7).reshape(n,t,h//P,w//P,c*f*P*P)


def fields(z):
    n,t,h,w,d=z.shape
    return z.reshape(n,t,h,w,2,20,P,P).permute(0,1,4,5,2,6,3,7).reshape(n,t,2,20,h*P,w*P)


class Head(nn.Module):
    def __init__(self,kind,w,l,memory=False):
        super().__init__()
        self.kind,self.l,self.memory=kind,l,memory
        stat=read_json(OUT/'norm.json')
        for key in ('mean','sd'):
            self.register_buffer(key,torch.tensor(stat[key]).view(1,1,2,1,1,1))
        if kind=='old':
            self.old=SimpleCorrector()
            return
        if kind=='frame':
            # A framewise mapping. Pixel-unshuffle is invertible, with no temporal mixing.
            self.single_in=nn.Conv2d(2*8*8,w,1)
            self.single_pos=nn.Linear(2,w)
            self.single_space=nn.Conv2d(w,w,3,padding=1)
            self.single_mix=nn.Sequential(nn.Conv2d(w,w,1),nn.SiLU(),nn.Conv2d(w,w,1))
            self.single_out=nn.Conv2d(w,2*8*8,1)
            nn.init.zeros_(self.single_out.weight);nn.init.zeros_(self.single_out.bias)
            return
        self.h=nn.Linear(D,w);self.b=nn.Linear(D,w)
        # Same number of parameters in M0 and M1. Packed memory retains signed
        # physical spatial patches, lead identity and each previous issued B.
        self.mem=nn.Linear(D*2+1,w,bias=False) if memory else None
        self.coord=nn.Linear(5,w)
        self.space=nn.Conv2d(w,w,3,padding=1)
        self.qkv=nn.Linear(w,3*w)
        self.norm=nn.LayerNorm(w)
        self.mix=nn.Sequential(nn.Linear(w,2*w),nn.SiLU(),nn.Linear(2*w,w))
        self.out=nn.Linear(w,D)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        if kind in ('single','dy'):
            self.state=nn.Linear(2*P*P,w,bias=False)
            self.time=nn.Linear(2,w)
            self.end=nn.Sequential(nn.SiLU(),nn.Linear(w,2*P*P))
            nn.init.normal_(self.end[-1].weight,std=.001);nn.init.zeros_(self.end[-1].bias)

    def encode(self,h,b,mb,mr,mask):
        n,t=b.shape[:2]
        z=self.b(patches((b-self.mean)/self.sd))+self.h(patches((h[:,None]-self.mean)/self.sd))
        if self.mem is not None and mb is not None:
            valid=mask.view(n,1,1,1,1)
            m=torch.cat((patches((mb-self.mean)/self.sd),patches(mr/.02),valid.expand_as(z[...,:1])),dim=-1)
            z=z+self.mem(m)*valid
        lead=torch.arange(1,t+1,device=b.device,dtype=b.dtype)
        grid=torch.meshgrid(lead,torch.linspace(-1,1,z.shape[2],device=b.device),
                             torch.linspace(-1,1,z.shape[3],device=b.device),indexing='ij')
        tm,yy,xx=grid
        pos=torch.stack((tm*20/self.l,tm*.4/12,(tm*.4).sin(),yy,xx),-1)
        z=z+self.coord(pos)
        folded=z.flatten(0,1).permute(0,3,1,2)
        z=z+torch.nn.functional.silu(self.space(folded).permute(0,2,3,1).reshape_as(z))
        q,k,v=self.qkv(self.norm(z)).permute(0,2,3,1,4).chunk(3,dim=-1)
        logits=(q@k.transpose(-1,-2))/math.sqrt(q.shape[-1])
        mask=torch.ones(t,t,dtype=torch.bool,device=b.device).triu(1)
        z=z+(logits.masked_fill(mask,-float('inf')).softmax(-1)@v).permute(0,3,1,2,4)
        return z+self.mix(self.norm(z))

    def forward(self,h,b,mb=None,mr=None,mask=None):
        if self.kind=='old':
            prev=torch.cat((h[:,None],b[:,:-1]),1)
            delta=self.old(((prev-self.mean)/self.sd).flatten(0,1),((b-self.mean)/self.sd).flatten(0,1))
            return .02*delta.reshape_as(b)
        if self.kind=='frame':
            n,t=b.shape[:2]
            x=((b-self.mean)/self.sd).transpose(2,3).reshape(-1,2,32,64)
            z=self.single_in(torch.nn.functional.pixel_unshuffle(x,8))
            j=torch.arange(1,t*20+1,device=b.device,dtype=b.dtype)
            pos=self.single_pos(torch.stack((j/self.l,j*.02),-1)).repeat(n,1)
            z=z+pos[:,:,None,None]
            z=z+torch.nn.functional.silu(self.single_space(z))
            z=z+self.single_mix(z)
            y=torch.nn.functional.pixel_shuffle(self.single_out(z),8)
            return .02*y.reshape(n,t,20,2,32,64).transpose(2,3)
        z=self.encode(h,b,mb,mr,mask)
        if self.kind=='direct':return .02*fields(self.out(z))
        if b.shape[1]*20!=self.l:raise ValueError("I/F needs the complete issued path")
        n=len(b);zero=z[:,0,...,:1].expand(-1,-1,-1,2*P*P)*0
        state=zero
        sched=[0] if self.kind=='single' else [j*self.l//4 for j in range(4)]
        def time(j):
            return self.time(z.new_tensor([j/self.l,j*.02]))
        def interior(e,j):
            if j==0:return zero
            if j==self.l:return e
            i,s=divmod(j-1,20)
            block=self.out(z[:,i]+self.state(e))
            return block.reshape(n,*z.shape[2:4],2,20,P*P)[:,:,:,:,s,:].flatten(-2)
        for i,j in enumerate(sched):
            e=self.end(z[:,-1]+self.state(state)+time(j))
            if i+1<len(sched):state=state+interior(e,sched[i+1])-interior(e,j)
        out=fields(self.out(z+self.state(e)[:,None]))
        end=fields(e.reshape(n,1,*e.shape[1:3],2,1,P*P).expand(-1,-1,-1,-1,-1,20,-1).reshape(n,1,*e.shape[1:3],D))
        return .02*torch.cat((out[:,:-1],torch.cat((out[:,-1:,:,:-1],end[:,:,:,-1:]),3)),1)
