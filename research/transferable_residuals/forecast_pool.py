"""Prequential risk of cheap forecast fields with one expensive unbacktested reference."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from external_data import ROOT
from fit_state import device,probability
from prefix_reliability import batch

sys.path.insert(0,str(ROOT/'reference/history_adapt'))
from history import experts

K=6
CUTS=[10,12]


def patch(fields):
    # [B,C,K,T,H,W] -> [B,C,T,4,8,K,64], disjoint 8x8 patches.
    b,c,k,t,h,w=fields.shape
    return fields.reshape(b,c,k,t,4,8,8,8).permute(0,1,3,4,6,2,5,7).reshape(b,c,t,4,8,k,64)


def gram(p):
    return (p@p.transpose(-1,-2))/64


def upper(g):
    ij=torch.triu_indices(g.shape[-2],g.shape[-1],device=g.device)
    return g[...,ij[0],ij[1]]


def evidence(x,q):
    m=x.mean(2,keepdim=True);h=x-m
    scale=patch(h[:,:,None]).square().mean((2,-1),keepdim=True)+.02*h.square().mean((2,3,4))[:,:,None,None,None,None,None]+1e-10
    pr=experts(x)
    forecasts=torch.cat([pr,q[:,:,None]],2)
    dp=patch(pr-q[:,:,None])
    diff=gram(dp)/scale
    back=[]
    for cut in CUTS:
        u=experts(x[:,:,:cut],8)-x[:,:,None,cut:cut+8]
        back.append(gram(patch(u)))
    g=torch.stack(back).mean(0)/scale
    bands=torch.stack([g[:,:,a:b].mean(2) for a,b in [(0,2),(2,5),(5,8)]],2)
    group=torch.tensor([0]*2+[1]*3+[2]*15,device=x.device)
    gh=bands.index_select(2,group)
    diagonal=gh.diagonal(dim1=-2,dim2=-1)
    std=diagonal.clamp_min(1e-9).sqrt()
    corr=gh/(std[...,None]*std[...,None,:]).clamp_min(1e-9)
    args=[diagonal.clamp_min(1e-9).log().clamp(-16,16),upper(corr),torch.asinh(upper(diff))]
    velocity=patch(h.diff(dim=2)[:,:,None]).square().mean((2,-1),keepdim=True)/scale
    q_energy=patch((q-m)[:,:,None]).square().mean(-1)/(scale.squeeze(-1))
    observed=torch.cat((scale.squeeze(-1).log().expand_as(q_energy),velocity.squeeze(-1).clamp_min(1e-9).log().expand_as(q_energy),q_energy.clamp_min(1e-9).log()),-1)
    diff0=patch((q[:,:,:1]-x[:,:,-1:])[:,:,None]).square().mean(-1)/(scale.squeeze(-1))
    lead=torch.linspace(0,1,20,device=x.device)[None,None,:,None,None,None].expand_as(q_energy)
    feat=torch.cat([*args,observed,diff0.clamp_min(1e-9).log().expand_as(q_energy),lead],-1)
    return feat,forecasts


class Blend(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.net=nn.Sequential(nn.Linear(53,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,7))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,features):
        f=features
        if self.arm in ('diagonal','unmeasured'):
            f=f.clone();f[...,6:27]=0.
            if self.arm=='unmeasured':f[...,:6]=0.
        if self.arm=='constant':f=torch.zeros_like(f)
        if self.arm=='no_q_input':
            f=f.clone();f[...,27:48]=0.;f[...,50:52]=0.
        logits=self.net(f)
        if self.arm in ('no_reference','no_q_input'):logits=torch.cat((logits[...,:6],torch.full_like(logits[...,-1:],-1e4)),-1)
        return logits.softmax(-1)

    def issue(self,x,q):
        feat,fc=evidence(x,q);p=self(feat).permute(0,1,5,2,3,4).repeat_interleave(8,-2).repeat_interleave(8,-1)
        return (p*fc).sum(2)


def recorded_view(x,q,y,kind,gen):
    if kind=='nominal':return x,q,y
    n=len(x);device=x.device
    t=torch.arange(20,device=device)[None]
    rand=lambda sh:torch.rand(sh,device=device,generator=gen)
    rate=torch.full((n,1),.13 if kind=='slow' else .045,device=device) if kind in ('slow','noise') else 10**(-1.7*rand((n,1)))
    # Observations and targets remain on opposite sides of the actual boundary, even when repeated within each half.
    def take(f,k):return f.gather(2,k.long()[:,None,:,None,None].expand(-1,2,-1,32,64))
    hx=take(x,(19-(19-t)*rate).round().clamp(0,19))
    target=take(y,((t+1)*rate).ceil().sub(1).clamp(0,19))
    if kind!='slow':
        donor=take(x.roll(1,0)-x.roll(1,0).mean(2,keepdim=True),rand((n,20)).argsort(1))
        hx=hx+(.05+.45*rand((n,1,1,1,1)))*donor
    if kind=='train':
        qq=take(q,((t+1)*rate).ceil().sub(1).clamp(0,19));q=torch.where(rand((n,1,1,1,1))<.5,q,qq)
    return hx,q,target


@torch.no_grad()
def prepare(role,kinds):
    x,q,y,meta=batch(role);result={}
    for i,kind in enumerate(kinds):
        fv=[];gg=[];units=[]
        for j in range(0,len(x),5):
            gen=torch.Generator(device='cuda').manual_seed(93372+173*i+j)
            xx,qq,yy=recorded_view(x[j:j+5],q[j:j+5],y[j:j+5],kind.split('_')[0],gen)
            features,forecasts=evidence(xx,qq)
            g=gram(patch(forecasts-yy[:,:,None]));u=(xx-xx.mean(2,keepdim=True)).square().flatten(1).mean(1)+.000004
            fv.append(features.half().cpu());gg.append(g.flatten(-2).cpu());units.append(u.cpu())
        result[kind]=(torch.cat(fv),torch.cat(gg),torch.cat(units))
    return result,meta


def objective(net,data,indices):
    f,g,u=[v[indices].cuda() for v in data]
    w=net(f.float());g=g.reshape(*w.shape[:-1],7,7)
    return ((w[...,None,:]@g@w[...,None]).flatten(1).mean(1)),u


@torch.no_grad()
def validation(net,valid,meta):
    out=[]
    for kind,data in valid.items():
        raw=[];base=[]
        for ids in np.array_split(np.arange(len(meta)),10):
            loss,_=objective(net,data,ids);raw+=loss.cpu().tolist()
            g=data[1][ids].reshape(len(ids),-1,7,7).diagonal(dim1=-2,dim2=-1).mean(1)
            base+=g.tolist()
        t=pd.DataFrame(meta).join(pd.DataFrame(base,columns=list('abcdefg'))).assign(pred=raw)
        a=t.groupby(['re','file']).mean(numeric_only=True).groupby('re').mean()
        denom=a.g if kind=='nominal' else a[['a','b','g']].min(1)
        out.append(float((a.pred/denom).mean()))
    return out


def train(arms,seeds,steps):
    device();kinds=['nominal','train_a','train_b'];tr,meta=prepare('fit',kinds);va,vm=prepare('source_selection',['nominal','slow','noise'])
    for seed in seeds:
        rng=np.random.default_rng(seed);ids=rng.choice(len(meta),(steps,8),p=probability(meta));views=rng.choice(kinds,steps,p=[.6,.2,.2])
        for arm in arms:
            torch.manual_seed(seed);net=Blend(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0015);best=float('inf');log=[]
            for i in range(steps+1):
                v=None
                if i%150==0 or i==steps:
                    v=validation(net,va,vm);crit=float(np.array([.5,.25,.25])@np.log(v))
                    if crit<best:
                        best=crit;torch.save(dict(weights=net.state_dict(),step=i,validation=v,crit=crit),ROOT/f'pool_{arm}_{seed}.pt')
                if i==steps:log.append(dict(step=i,nominal=v[0],slow=v[1],noise=v[2]));break
                loss,u=objective(net,tr[views[i]],ids[i]);value=(loss/u).mean()
                opt.param_groups[0]['lr']=.0015 if i<1600 else .0004;opt.zero_grad(set_to_none=True);value.backward();g=nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
                log.append(dict(step=i,loss=float(value),grad=float(g),nominal=v[0] if v else None,slow=v[1] if v else None,noise=v[2] if v else None))
            pd.DataFrame(log).to_csv(ROOT/f'pool_{arm}_{seed}.csv',index=False);print(arm,seed,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['joint','diagonal','unmeasured','no_reference']);p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--steps',type=int,default=2400)
    a=p.parse_args();train(a.arms,a.seeds,a.steps)
