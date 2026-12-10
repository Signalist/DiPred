"""Learn fixed-marginal covariance from the observed prefix alone."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import load
from fit_state import device,probability
from law import Law,gaussian,matrix
from queries import ROOT as QUERY,linear_weights,query
from mean.mean_model import restore

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'reference'))
from ref_law import law_load


def observed_features(z,law):
    h=(.1*z[:,:2,None]+.02*z[:,2:42].reshape(-1,2,20,32,64))
    states=[h[:,:,k:k+17].transpose(1,2).reshape(-1,2,32,64) for k in range(4)]
    residual=states[-1]-law(*states[:3]);delta=states[-1]-states[-2]
    def stack(field):
        f=field.reshape(len(h),17,2,32,64).flatten(1,2)
        return F.avg_pool2d(torch.asinh(f/.002),2)
    return stack(residual),stack(delta)


def probes():
    vec=linear_weights('cuda');masks=[];rng=np.random.default_rng(9042)
    for i in range(12):
        f=torch.zeros_like(vec[0]);t=int(rng.integers(16));x=int(rng.integers(53));y=int(rng.integers(21))
        patch=f[i%2,t:t+5,y:y+10,x:x+10];patch.fill_(1/patch.numel());masks.append(f)
    return torch.cat([vec,torch.stack(masks)])


def sep_variance(s,prior,weights):
    result=[]
    for w in weights:
        m=matrix(w);rows=torch.where(m.abs().sum(1)>0)[0];cols=torch.where(m.abs().sum(0)>0)[0]
        mat=matrix(s)[:,rows][:,:,cols]*m[rows][:,cols]
        cy=prior.cy[rows][:,rows];tx=prior.tx[cols][:,cols]
        result.append(((cy@mat@tx)*mat).sum((-1,-2)))
    return torch.stack(result,1).clamp_min(1.e-15)


class Factors(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.features=nn.Sequential(nn.Conv2d(36,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU())
        self.output=nn.Conv2d(32,160,1);self.mix=nn.Linear(32,1)
        nn.init.zeros_(self.mix.weight);nn.init.constant_(self.mix.bias,-2.0)

    def forward(self,h):
        # Location channels allow the unconditional arm to learn non-stationary covariance.
        ry=torch.linspace(-1,1,h.size(-2),device=h.device);rx=torch.linspace(-1,1,h.size(-1),device=h.device)
        grid=torch.stack(torch.broadcast_tensors(ry[:,None],rx[None,:])).expand(len(h),-1,-1,-1)
        f=self.features(torch.cat((torch.zeros_like(h) if self.arm=='static' else h,grid),1))
        alpha=torch.sigmoid(self.mix(f.mean((-2,-1)))).squeeze(1)
        l=F.interpolate(self.output(f),size=(32,64),mode='bilinear',align_corners=False).reshape(len(h),4,2,20,32,64)
        return F.normalize(l,dim=1,eps=1e-12),alpha

    def draw(self,h,s,prior,members,rng):
        u,a=self(h);a=a[:,None,None,None,None]
        w=torch.randn((members,len(s),4),device=s.device,generator=rng)
        added=torch.einsum('snk,nkctyx->snctyx',w,u)*s
        return prior.sample(s,members,rng)*(1-a).sqrt()+added*a.sqrt()


@torch.no_grad()
def dataset(role,prior,centre,local,weights):
    d=load(role);data=[]
    for z,e in zip(d['z'].split(6),d['e'].split(6)):
        z=z.cuda();e=e.cuda();s=prior.scale(z);m=centre.location(z,s)
        h,raw=observed_features(z,local)
        target=(e-m).flatten(1)@weights.flatten(1).T
        data.append((h,raw,s,target,sep_variance(s,prior,weights)))
    return tuple(torch.cat(x) for x in zip(*data)),d['rows']


def score(net,arm,group,ix,weights,unit):
    hist,raw,s,y,base=group
    f,a=net((hist if arm=='innov' else raw)[ix])
    q=(f*s[ix,None]).flatten(2)@weights.flatten(1).T
    var=(1-a[:,None])*base[ix]+a[:,None]*q.square().sum(1)
    return gaussian(y[ix],var.clamp_min(1e-15).sqrt())/unit,a


def train(seed,arms,steps):
    device();prior=Law('separable');centre=restore('biv',42,2250);local=law_load().cuda();weights=probes()
    tr,trrows=dataset('fit',prior,centre,local,weights)
    va,varows=dataset('source_selection',prior,centre,local,weights)
    units=torch.as_tensor(probability(trrows),device='cuda',dtype=torch.float32)@tr[3].abs()
    units[:5]=torch.load(QUERY/'audit_scalar.pt',map_location='cuda')['query_unit'][:5]
    valweight=torch.as_tensor(probability(varows),device='cuda',dtype=torch.float32)
    ids=np.random.default_rng(seed).choice(len(trrows),(steps,8),p=probability(trrows))
    base=((gaussian(va[3],va[4].sqrt())/units)[:,:5].mean(1)*valweight).sum().item()
    for arm in arms:
        torch.manual_seed(seed);net=Factors(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0007);best=float('inf')
        with (ROOT/f'factor_{arm}_{seed}.csv').open('w') as out:
            log=csv.writer(out);log.writerow(['step','train','gradient','held_CRPS','held_separable','held_alpha'])
            for k in range(steps+1):
                held=alpha=None
                if k%100==0 or k==steps:
                    with torch.no_grad():
                        scores=[];mix=[]
                        for ix in np.array_split(np.arange(len(varows)),10):
                            scores_i,a=score(net,arm,va,ix,weights,units);scores.append(scores_i[:,:5].mean(1));mix.append(a)
                        held=float(valweight@torch.cat(scores));alpha=float(valweight@torch.cat(mix))
                    if held<best:
                        best=held;torch.save(dict(arm=arm,seed=seed,step=k,score=held,base=base,weights=net.state_dict()),ROOT/f'factor_{arm}_{seed}.pt')
                if k==steps:log.writerow([k,None,None,held,base,alpha]);break
                loss=score(net,arm,tr,ids[k],weights,units)[0].mean();opt.zero_grad(set_to_none=True)
                loss.backward();grad=nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                log.writerow([k,float(loss.detach()),float(grad),held,base,alpha])
                if held is not None:out.flush()
        print(arm,seed,best,base,100*(1-best/base),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--arms',nargs='+',default=['innov','raw','static']);p.add_argument('--steps',type=int,default=1200)
    a=p.parse_args();train(a.seed,a.arms,a.steps)
