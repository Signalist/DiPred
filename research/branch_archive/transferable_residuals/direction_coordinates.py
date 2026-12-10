"""Predict the projections of the remaining physical error on queryable forecast directions."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from fit_state import device,probability
from external_data import ROOT
from forecast_pool import patch,recorded_view
from history_bridge import restore_parts,history_gate_inputs
from history import features,risk_logits
from prefix_reliability import batch

def metric(x,y):return (x*y).mean(-1,keepdim=True)


def representation(model,x,q):
    f,ratio,h=history_gate_inputs(model,x,q)
    _,scale,m,candidates,risk=features(x)
    emp=m+scale[:,:,None]*(risk_logits(risk).softmax(2)*candidates).sum(2)
    t=x.new_tensor([-.3,-.1,.1,.3]);slope=(x[:,:,-4:]*t[None,None,:,None,None]).sum(2,keepdim=True)
    lead=torch.arange(1,21,device=x.device)[None,None,:,None,None];trend=x[:,:,-1:]+slope*4*(1-(-lead/4).exp())
    make=lambda p:patch((p-h)[:,:,None]).squeeze(-2)
    r=torch.stack([make(p) for p in [q,emp,trend]],-2)
    scales=metric(r,r).clamp_min(1e-15).sqrt()
    measured=(f[...,6]+f[...,8]).exp().clamp_min(1e-12).sqrt()
    u=r/scales
    parts=[]
    for i in range(3):
        v=r[...,i,:]
        for before in parts:v=v-metric(v,before)*before
        parts.append(v/metric(v,v).clamp_min(1e-14).sqrt())
    ortho=torch.stack(parts,-2)
    gram=(u@u.transpose(-1,-2))/64
    ii,jj=[0,0,1],[1,2,2]
    inp=torch.cat([f,ratio[...,None],(scales.squeeze(-1)/measured[...,None]+1e-9).log().clamp(-16,16),gram[...,ii,jj]],-1)
    direct_scale=(scales.squeeze(-1)/(.5*f[...,8:9]).exp()+1e-9).log().clamp(-16,16)
    return torch.cat([inp,direct_scale],-1),h,r,ortho,measured


class Coefficients(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.net=nn.Sequential(nn.Linear(17,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,4))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,f,measured):
        ordinary=f[...,17:20]
        f=f[...,:17]
        if self.arm=='no_risk':
            f=f.clone();f[...,6]=0.;f[...,10]=f[...,5];f[...,11:14]=ordinary
            measured=(.5*f[...,8]).exp()
        if self.arm=='history_only':
            f=f.clone();f[...,[2,3,5,7,10,11,14,15]]=0.
        outputs=self.net(f)
        coeff=outputs[...,:3]
        if self.arm=='raw':a=coeff
        else:a=measured[...,None]*(2*outputs[...,3:].tanh()).exp()*coeff.tanh()
        if self.arm=='q_only':a=a*torch.tensor([1,0,0],device=f.device)
        if self.arm=='history_only':a=a*torch.tensor([0,1,1],device=f.device)
        return a


def choose_basis(arm,r,o):
    if arm=='raw':return r
    if arm in ('normalized','history_only'):
        return r/metric(r,r).clamp_min(1e-14).sqrt()
    return o


def unpatch(p):
    n=len(p);return p.reshape(n,2,20,4,8,8,8).permute(0,1,2,3,5,4,6).reshape(n,2,20,32,64)


@torch.no_grad()
def prepare(role,kinds):
    x,q,y,meta=batch(role);hist=restore_parts('learned_risk',42);out={}
    for k,kind in enumerate(kinds):
        records=[]
        for j in range(0,len(x),5):
            xx,qq,yy=recorded_view(x[j:j+5],q[j:j+5],y[j:j+5],kind.split('_')[0],torch.Generator(device='cuda').manual_seed(93823+87*k+j))
            f,h,r,o,m=representation(hist,xx,qq)
            e=patch((yy-h)[:,:,None]).squeeze(-2)
            coord=[]
            for arm in ['ortho','raw','normalized']:
                a=choose_basis(arm,r,o);cov=a@a.transpose(-1,-2)/64;dot=(a*e.unsqueeze(-2)).mean(-1)
                coord.append(torch.cat((dot,cov.flatten(-2)),-1))
            r0=e.square().mean(-1);base=torch.stack([(v-yy).square().flatten(1).mean(1) for v in (qq,xx.mean(2,keepdim=True),xx[:,:,-1:])],1)
            unit=(xx-xx.mean(2,keepdim=True)).square().flatten(1).mean(1)+.000004
            records.append((f,m,r0,torch.stack(coord,-2),base,unit))
        out[kind]=tuple(torch.cat(a) for a in zip(*records))
    return out,meta


def errors(net,data,ids):
    f,m,r0,stat,_,unit=(a[ids] for a in data);c=net(f,m)
    j=1 if net.arm=='raw' else (2 if net.arm in ('normalized','history_only') else 0)
    t=stat[...,j,:];dot=t[...,:3];g=t[...,3:].reshape(*c.shape[:-1],3,3)
    err=r0-2*(c*dot).sum(-1)+(c.unsqueeze(-2)@g@c.unsqueeze(-1)).squeeze(-1).squeeze(-1)
    return err.flatten(1).mean(1),unit


@torch.no_grad()
def evaluate(net,va,meta):
    scores=[]
    for kind,dat in va.items():
        p=torch.cat([errors(net,dat,ix)[0] for ix in np.array_split(np.arange(len(meta)),8)])
        t=pd.DataFrame(meta).join(pd.DataFrame(dat[4].cpu().numpy(),columns=['q','m','l'])).assign(p=p.cpu().numpy()).groupby(['re','file']).mean(numeric_only=True).groupby('re').mean()
        scores.append(float((t.p/(t.q if kind=='nominal' else t[['q','m','l']].min(1))).mean()))
    return scores


def train(seeds,arms,steps):
    device();tr,meta=prepare('fit',['nominal','train_a','train_b']);va,vm=prepare('source_selection',['nominal','slow','noise'])
    for seed in seeds:
        rng=np.random.default_rng(seed);ids=rng.choice(len(meta),(steps,8),p=probability(meta));modes=rng.choice(list(tr),steps,p=[.5,.25,.25])
        for arm in arms:
            torch.manual_seed(seed);m=Coefficients(arm).cuda();op=torch.optim.AdamW(m.parameters(),lr=.0015);best=float('inf');log=[]
            for i in range(steps+1):
                val=None
                if i%150==0 or i==steps:
                    val=evaluate(m,va,vm);crit=float(np.array([.5,.25,.25])@np.log(val))
                    if crit<best:best=crit;torch.save(dict(weights=m.state_dict(),score=val,step=i),ROOT/f'direction_{arm}_{seed}.pt')
                if i==steps:log.append(dict(step=i,nominal=val[0],slow=val[1],noise=val[2]));break
                mse,unit=errors(m,tr[modes[i]],ids[i]);loss=(mse/unit).mean()
                op.param_groups[0]['lr']=.0015 if i<1600 else .0004;op.zero_grad(set_to_none=True);loss.backward();g=nn.utils.clip_grad_norm_(m.parameters(),2);op.step()
                log.append(dict(step=i,loss=float(loss),grad=float(g),nominal=val[0] if val else None,slow=val[1] if val else None,noise=val[2] if val else None))
            pd.DataFrame(log).to_csv(ROOT/f'direction_{arm}_{seed}.csv',index=False);print(arm,seed,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['ortho','normalized','q_only','raw','no_risk','history_only']);p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--steps',type=int,default=2400);a=p.parse_args();train(a.seeds,a.arms,a.steps)
