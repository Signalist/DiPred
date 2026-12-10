"""Keep a learned reliability gate inside the frozen-anchor additive corrector."""

from dataclasses import fields

import torch
from torch import nn

from conditional_head import ConditionalHead
from split_field_net import Features,difference

ARMS=("half_query","scalar_query","global_signed_query","local_signed_query","local_unsigned_query")
LEARNED=ARMS[2:]


def candidates(data,j):
    native=data.native[j]
    history=data.history[j]
    return native,history,native[:,10:12].sinh(),history[:,10:12].sinh()


def energy_map(x):
    return x.square().sum(1,keepdim=True)


def requery(native_features, native, history, confidence):
    line=torch.lerp(history,native,confidence)
    magnitude=torch.lerp(energy_map(history),energy_map(native),confidence).sum((3,4),keepdim=True)
    base=energy_map(line).sum((3,4),keepdim=True)
    scaling=(magnitude.clamp_min(1e-20)/base.clamp_min(1e-20)).sqrt()
    safe=torch.where(base>1e-20,line*scaling,line)
    return torch.cat((native_features[:,:10],safe.asinh(),difference(safe).asinh()),dim=1)


def observe(p,j):
    v=p.initial[j]
    history=v[:,:40].sinh().reshape(len(j),2,20,*v.shape[-2:])
    summary=history.square().mean((1,2),keepdim=False).sqrt()[:,None]
    motion=history.diff(dim=2).square().mean((1,2),keepdim=False).sqrt()[:,None]
    return summary.log1p(),motion.log1p(),v[:,40:]


class QueryGate(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown query form: {arm}")
        self.arm=arm
        self.corrector=ConditionalHead()
        if arm=="scalar_query":
            self.router=nn.Conv3d(5,1,1)
        elif arm in LEARNED:
            self.router=nn.Sequential(nn.Conv3d(16,8,1),nn.SiLU(),nn.Conv3d(8,1,1))
        if arm!="half_query":
            head=self.router[-1] if isinstance(self.router,nn.Sequential) else self.router
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def confidence(self,p,j,native_features,native,history):
        shp=native[:,:1].shape
        if self.arm=="half_query":
            return native.new_full(shp,.5)
        summary,motion,signed=observe(p,j)
        clock=native_features[:,8:10]
        if self.arm=="scalar_query":
            excess=energy_map(native-history).mean((3,4),keepdim=True).sqrt().log1p()
            support=signed.sinh().square().mean((1,2,3),keepdim=True).sqrt().log1p().unsqueeze(2)
            observed=motion.mean((2,3),keepdim=True).unsqueeze(2)
            global_=torch.cat((observed.expand_as(excess),support.expand_as(excess),excess,
                               clock.mean((3,4),keepdim=True)),dim=1)
            return self.router(global_).sigmoid().expand(shp)
        if self.arm=="local_unsigned_query":
            signed=signed.abs()
        past=torch.cat((summary,motion,signed),dim=1).unsqueeze(2).expand(-1,-1,shp[2],-1,-1)
        packed=torch.cat((past,native.asinh(),history.asinh(),clock),dim=1)
        logits=self.router(packed)
        if self.arm=="global_signed_query":
            logits=logits.mean((3,4),keepdim=True).expand(shp)
        return logits.sigmoid()

    def forward(self,data,j):
        nf,_,native,history=candidates(data,j)
        gate=self.confidence(data,j,nf,native,history)
        packet={f.name:getattr(data,f.name)[j] for f in fields(data) if f.name!="native"}
        packet["native"]=requery(nf,native,history,gate)
        x=Features(**packet)
        ids=torch.arange(len(j),device=j.device)
        point,delta,state=self.corrector(x,ids,"local_additive")
        return point,delta,state,gate
