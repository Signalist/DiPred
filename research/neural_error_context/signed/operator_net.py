"""Learn a new physical residual field from positive-lag observed support episodes."""
from paths import HERE
import torch
from torch import nn
from torch.nn import functional as F

def local(a):
    sh=a.shape
    return F.avg_pool2d(F.pad(a.reshape(-1,1,*sh[-2:]),(2,2,2,2),mode='replicate'),5,stride=1).reshape(sh)

def scale(x):
    m=x.mean(2,keepdim=True);d=x-m
    s=(local(d.square().mean(2))+.025*d.square().mean((2,3,4))[:,:,None,None]+1e-9).sqrt()[:,:,None]
    return m,s

def support(x,m,s,arm):
    # All target offsets lie inside X. Each prefix emits persistence, mean, constant slope.
    ks=[];vs=[];raw=[]
    for cut in (8,11,14):
        past=x[:,:,:cut];mu=past.mean(2);last=past[:,:,-1];slope=(past[:,:,-2:].mean(2)-past[:,:,-4:-2].mean(2))/2
        for ahead in (1,3,6):
            z=x[:,:,cut+ahead-1];ref=[last,mu,last+ahead*slope]
            ks.append(torch.cat(((last-m[:,:,0])/s[:,:,0],(last-mu)/s[:,:,0],slope/s[:,:,0],torch.full_like(last[:,:1],ahead/6)),1))
            vs.append(torch.cat([(z-r)/s[:,:,0] for r in ref],1))
            raw.append(torch.cat([(last-m[:,:,0])/s[:,:,0],(mu-m[:,:,0])/s[:,:,0],slope/s[:,:,0]],1))
    keys=torch.stack(ks,1);v=torch.stack(vs,1)
    if arm=='square':v=v.square()
    elif arm=='mispair':v=v.flip(1).roll((7,11),(-2,-1))
    elif arm in ('raw','direct'):v=torch.stack(raw,1)
    return keys.asinh(),v.asinh()

class Operator(nn.Module):
    def __init__(self,arm,width=32):
        super().__init__();self.arm=arm;dim=12
        self.key=nn.Sequential(nn.Conv2d(7,dim,1),nn.SiLU(),nn.Conv2d(dim,dim,1))
        self.value=nn.Sequential(nn.Conv2d(13,dim,1),nn.SiLU(),nn.Conv2d(dim,dim,1))
        self.query=nn.Conv2d(124,dim,1)
        self.body=nn.Sequential(nn.Conv2d(124+dim,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.output=nn.Conv2d(width,80,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,x,q,h,parts=False):
        m,s=scale(x);base=x-m
        if self.arm=='xonly':q=h
        u=torch.cat([(base/s).flatten(1,2).asinh(),((q-m)/s).flatten(1,2).asinh(),((h-m)/s).flatten(1,2).asinh(),
                     (m[:,:,0]/.1).asinh(),(s[:,:,0]/.02).log().clamp(-12,8)],1)
        k,v=support(x,m,s,self.arm)
        n,t,_,height,width=k.shape
        key=self.key(k.flatten(0,1)).reshape(n,t,-1,height,width)
        vals=self.value(torch.cat([k,v],2).flatten(0,1)).reshape_as(key)
        if self.arm=='direct':
            state=vals.mean(1)+key.mean(1)*0+self.query(u)*0
        else:
            weights=((key*self.query(u)[:,None]).sum(2)/key.size(2)**.5).softmax(1);state=(vals*weights[:,:,None]).sum(1)
        logits,field=self.output(self.body(torch.cat([u,state],1))).float().chunk(2,1)
        trust=logits.reshape_as(q).sigmoid();delta=field.reshape_as(q)*s
        if self.arm=='gate_only':delta=delta*0
        center=torch.lerp(h,q,trust);pred=center+delta
        return (pred,center,delta,trust,state) if parts else pred


def build_model(arm):
    if arm.startswith('proxy_'):
        from coherent import CoherentOperator
        return CoherentOperator(arm)
    return Operator(arm)
