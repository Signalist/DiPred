"""Local calibration from legal inputs. Future answers are absent from every function here."""
import torch
from torch import nn
from plaus_net import stats,deltas,direction

ARMS=('mixed','mixed_precondition','raw','direct','temporal','temporal_confidence','amplitude','confidence','local','local_precondition')


def tile(x):
    n,c,t,h,w=x.shape
    return x.reshape(n,c,t//4,4,h//8,8,w//8,8).mean((3,5,7))


def lift(a):
    return a.repeat_interleave(4,2).repeat_interleave(8,3).repeat_interleave(8,4)


def rms(z):
    return tile(z.square()).clamp_min(0).sqrt()


def expanded_like(z,target):
    return z.expand_as(target)


def inputs(x,bank,c):
    m,s=stats(x);ss=rms(s.expand_as(c)).clamp_min(1e-7)
    cf=c-m
    lead=torch.arange(5,device=x.device).view(1,1,-1,1,1)/4
    laws=[rms(cf)/ss,rms(c-x[:,:,-1:])/ss,rms(deltas(c,x,1))/ss,
          rms(deltas(c,x,4))/ss,rms(c-bank[:,:,0])/ss,rms(c-bank[:,:,6])/ss,
          rms((bank-bank.mean(2,True)).square().mean(2).clamp_min(1e-14).sqrt())/ss,
          rms(x-x.mean(2,True))/ss,ss/.02]
    vals=[v.asinh() for v in laws]
    vals+= [lead.expand_as(ss),torch.sign(tile(cf))*((tile(cf).abs()/ss).asinh())]
    return torch.stack(vals,-1),ss,m,s


class Calibrate(nn.Module):
    def __init__(self):
        super().__init__();self.n=nn.Sequential(nn.Linear(15,24),nn.SiLU(),nn.Linear(24,1))
        nn.init.zeros_(self.n[-1].weight);nn.init.zeros_(self.n[-1].bias)
    def forward(self,f):
        return self.n(f).squeeze(-1)


def arrangement(x,bank,c,models,arms):
    base,ss,m,s=inputs(x,bank,c)
    templates={};cred={}
    if any(a in arms for a in ('mixed','mixed_precondition','confidence','temporal_confidence')):
        g,logit=direction(models['mixed'],x,bank,c)
        gm=rms(g)
        cred['mixed']=(gm/gm.mean((1,2,3,4),keepdim=True).clamp_min(1e-16)).asinh(),logit.asinh()[:,None,None,None,None].expand_as(ss)
        templates['mixed']=g
        templates['mixed_precondition']=g*s.square()
    if any(a in arms for a in ('local','local_precondition')):
        g,logit=direction(models['local'],x,bank,c)
        gm=rms(g)
        cred['local']=(gm/gm.mean((1,2,3,4),keepdim=True).clamp_min(1e-16)).asinh(),logit.asinh()[:,None,None,None,None].expand_as(ss)
        templates['local']=g
        templates['local_precondition']=g*s.square()
    if 'raw' in arms:
        g,logit=direction(models['raw'],x,bank,c)
        gm=rms(g)
        cred['raw']=(gm/gm.mean((1,2,3,4),keepdim=True).clamp_min(1e-16)).asinh(),logit.asinh()[:,None,None,None,None].expand_as(ss)
        templates['raw']=g
    if 'direct' in arms:
        templates['direct']=models['direct'](x,bank,c)-c
    templates['temporal']=deltas(c,x,1);templates['temporal_confidence']=templates['temporal']
    templates['amplitude']=c-m;templates['confidence']=c-m
    out={}
    for arm in arms:
        z=templates[arm];size=rms(z).clamp_min(1e-14);u=z*lift(ss/size)
        diff=deltas(c,x,1)
        cosine=tile(z*diff)/(size*rms(diff)).clamp_min(1e-15)
        norm=size/size.mean((1,2,3,4),keepdim=True).clamp_min(1e-15)
        if arm.startswith('local'):power,score=cred['local']
        elif arm=='raw':power,score=cred['raw']
        elif arm in ('mixed','mixed_precondition','confidence','temporal_confidence'):power,score=cred['mixed']
        else:power=score=torch.zeros_like(ss)
        f=torch.cat((base,torch.stack((norm.asinh(),cosine,power,score),-1)),-1)
        out[arm]=(f.detach(),u.detach())
    return out
