"""Frozen-base additive heads with independent forecast and memory access rules."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .common import N,L,DT,patches,fields,read_json,data

W=64
PACK=640
END=32
SPECS={
    'PD':('P','D','signed','direct',1),'PF':('P','F','signed','direct',1),
    'GD':('G','D','signed','direct',1),'GF':('G','F','signed','direct',1),
    'bias':('G','F','bias','direct',1),'observed':('G','F','observed','direct',1),
    'map':('G','F','map','direct',1),'oldB':('G','F','oldB','direct',1),'none':('G','F','none','direct',1),
    'always':('G','F','none','direct',1),'latent':('G','F','signed','latent',1),
    'linear':('G','F','signed','linear',1),'single':('G','F','signed','nonlinear',1),
    'two':('G','F','signed','nonlinear',2),'four':('G','F','signed','nonlinear',4),
}


class Increment(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.forecast_scope,self.memory_scope,self.representation,self.decoder,self.rounds=SPECS[arm]
        norm=read_json(data.OUT/'norm.json')
        for name in ('mean','sd'):
            self.register_buffer(name,torch.tensor(norm[name]).reshape(1,1,2,1,1,1))
        self.history=nn.Linear(PACK,W);self.forecast=nn.Linear(PACK,W)
        self.position=nn.Linear(4,W)
        self.space=nn.Conv2d(W,W,3,padding=1)
        self.qkv=nn.Linear(W,3*W);self.norm=nn.LayerNorm(W)
        self.target_key=nn.Linear(W,16)
        self.target_time=nn.Linear(2,16)
        self.source_key=nn.Linear(32,16)
        self.source_time=nn.Linear(3,16)
        self.pair_time=nn.Sequential(nn.Linear(3,12),nn.SiLU(),nn.Linear(12,1))
        self.memory=nn.Linear(2*PACK,W)
        self.mix=nn.Sequential(nn.LayerNorm(W),nn.Linear(W,2*W),nn.SiLU(),nn.Linear(2*W,W))
        self.out=nn.Linear(W,PACK)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        if self.decoder!='direct':
            self.state=nn.Linear(END,W,bias=False)
            self.phase=nn.Linear(2,W)
            self.terminal=nn.Sequential(nn.LayerNorm(W),nn.SiLU(),nn.Linear(W,END))
            if self.decoder!='latent':
                nn.init.zeros_(self.terminal[-1].weight);nn.init.zeros_(self.terminal[-1].bias)
        self.register_buffer('j',torch.arange(1,L+1).float())
        t,y,x=torch.meshgrid(torch.arange(1,N+1).float(),torch.linspace(-1,1,8),
                             torch.linspace(-1,1,16),indexing='ij')
        self.register_buffer('where',torch.stack((t/N,t*.4,y,x),-1))

    def current(self,h,b):
        z=self.history(patches((h[:,None]-self.mean)/self.sd))+self.forecast(patches((b-self.mean)/self.sd))
        z=z+self.position(self.where)
        spatial=self.space(z.flatten(0,1).permute(0,3,1,2))
        z=z+F.silu(spatial.permute(0,2,3,1).reshape_as(z))
        q,k,v=self.qkv(self.norm(z)).permute(0,2,3,1,4).chunk(3,-1)
        score=q@k.transpose(-1,-2)/math.sqrt(W)
        if self.forecast_scope=='P':
            score=score.masked_fill(torch.ones(N,N,device=b.device,dtype=torch.bool).triu(1),-torch.inf)
        return z+(score.softmax(-1)@v).permute(0,3,1,2,4)

    def source(self,h,b,mb,mr,intervention):
        if self.representation=='none':
            # Parameter-matched control, entirely functions of current legal H and B.
            return (b-self.mean)/self.sd, ((h[:,:,-1:][:,None]-self.mean)/self.sd).expand_as(b)
        raw=(mb-self.mean)/self.sd
        if intervention=='zero':mr=torch.zeros_like(mr)
        if intervention=='reverse':mr=mr.flip((1,3))
        if intervention=='bias':mr=mr.mean((1,3,4,5),keepdim=True).expand_as(mr)
        if intervention=='spatialmean' or self.representation=='map':mr=mr.mean((1,3),keepdim=True).expand_as(mr)
        if intervention in ('early','late'):
            mr=mr.clone()
            if intervention=='early':mr[:,:N//2]=0
            else:mr[:,N//2:]=0
        if self.representation=='observed':return raw,(mb+mr-self.mean)/self.sd
        if self.representation=='oldB':return raw,torch.zeros_like(mr)
        if self.representation=='bias':mr=mr.mean((1,3,4,5),keepdim=True).expand_as(mr)
        return raw,mr/.02

    def read(self,z,src,clock,return_attention=False):
        values=torch.cat(src,2).permute(0,1,3,2,4,5).reshape(-1,L,4,32,64)
        coarse=F.avg_pool2d(values.flatten(0,1),(16,16)).reshape(len(z),L,32)
        lead=self.j; qfrac=lead/L
        age=(clock[:,1:2]-clock[:,:1])-lead[None]*DT
        src_time=torch.stack((qfrac.expand_as(age),age,clock[:,:1].expand_as(age)),-1)
        target=self.target_key(z.mean((2,3))).repeat_interleave(20,1)
        target=target+self.target_time(torch.stack((qfrac,lead*DT),-1))[None]
        keys=self.source_key(coarse)+self.source_time(src_time)
        gap=age[:,None,:]+lead[None,:,None]*DT
        coords=torch.stack((qfrac[None,:,None].expand_as(gap),qfrac[None,None,:].expand_as(gap),gap),-1)
        score=target@keys.transpose(-1,-2)/4+self.pair_time(coords).squeeze(-1)
        if self.memory_scope=='D':
            block=(lead.long()-1)//20
            score=score.masked_fill(block[None,:]>block[:,None],-torch.inf)
        weights=score.softmax(-1)
        read=(weights@values.flatten(2)).reshape(len(z),N,20,4,32,64).transpose(2,3)
        m=self.memory(patches(read))
        return (m,weights) if return_attention else m

    def decode(self,z,e):
        state=self.state(e)[:,None]
        if self.decoder=='linear':conditioned=z+state
        else:conditioned=z+F.silu(z+state)-F.silu(z)
        return self.out(conditioned)

    @staticmethod
    def take(pack,j):
        n=len(pack);i,s=divmod(j-1,20)
        return pack[:,i].reshape(n,8,16,2,20,16)[:,:,:,:,s,:].flatten(-2)

    def at(self,z,e,j):
        if j==0:return torch.zeros_like(e)
        if j==L:return e
        return self.take(self.decode(z,e),j)

    def conditioned(self,z,remove_endpoint=False):
        if self.decoder=='direct':return fields(self.out(z))
        state=z.new_zeros(len(z),8,16,END)
        schedule=[i*L//self.rounds for i in range(self.rounds)]
        for i,j in enumerate(schedule):
            phase=self.phase(self.j.new_tensor([j/L,j*DT]))
            e=self.terminal(z[:,-1]+self.state(state)+phase)
            if i+1<len(schedule):
                state=state+self.at(z,e,schedule[i+1])-self.at(z,e,j)
        if remove_endpoint:e=torch.zeros_like(e)
        out=fields(self.decode(z,e))
        if self.decoder=='latent':return out
        endpoint=e.reshape(len(e),8,16,2,4,4).permute(0,3,1,4,2,5).reshape(len(e),2,32,64)
        return torch.cat((out[:,:-1],torch.cat((out[:,-1:,:,:-1],endpoint[:,None,:,None]),3)),1)

    def forward(self,h,b,mb,mr,valid,clock,intervention=None):
        z=self.current(h,b)
        z=z+self.read(z,self.source(h,b,mb,mr,intervention),clock)
        inc=.02*self.conditioned(z+self.mix(z),remove_endpoint=intervention=="noendpoint").float()
        if self.arm=='always':return inc
        return torch.where(valid.reshape(-1,1,1,1,1,1),inc,torch.zeros_like(inc))


def predict_increment(net,*args,intervention=None):
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        return net(*args,intervention=intervention)
