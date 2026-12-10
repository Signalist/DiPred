"""A frozen learned historical centre with a history-calibrated increment from one diffusion path."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from external_data import ROOT
from fit_state import device,probability
from prefix_reliability import batch
from forecast_pool import patch,recorded_view
from readout_parts import restore_parts

# The gate uses the observed retrospective errors of the *same* neural history predictor
# at two prefix cutpoints. Left padding uses that cut's own first field only.
def history_gate_inputs(model,x,q):
    h=model(x)
    def regional(v):return patch(v[:,:,None]).square().mean((-1,-2))
    parts=[]
    for cut in (10,12):
        short=x[:,:,:cut];pad=short[:,:,:1].expand(-1,-1,20-cut,-1,-1)
        pre=model(torch.cat((pad,short),2));err=pre[:,:,:8]-x[:,:,cut:cut+8]
        parts.append(regional(err))
    er=torch.stack(parts).mean(0)
    group=torch.as_tensor([0]*2+[1]*3+[2]*15,device=x.device)
    risk=torch.stack([er[:,:,a:b].mean(2) for a,b in [(0,2),(2,5),(5,8)]],2).index_select(2,group)
    behind=x.mean(2,keepdim=True)
    var=regional(x-behind).mean(2,keepdim=True).expand_as(risk).clamp_min(1e-10)
    gap=regional(q-h)
    # Compare raw local discrepancies, intra-prefix variability, and the reference's boundary jump.
    valid=[regional(x.diff(dim=2)).mean(2,keepdim=True).expand_as(risk)/var,regional(h-behind)/var,regional(q-behind)/var,
           regional(q[:,:,:1]-x[:,:,-1:]).expand_as(risk)/var,regional(h[:,:,:1]-x[:,:,-1:]).expand_as(risk)/var,
           gap/var,risk/var]
    def angle(a,b):
        aa=patch(a[:,:,None]);bb=patch(b[:,:,None]);dot=(aa*bb).mean((-1,-2))
        return dot/(regional(a)*regional(b)+1e-18).sqrt()
    feat=torch.stack([*[(r+1e-8).log().clamp(-14,14) for r in valid],angle(q-behind,h-behind),var.log().clamp(-20,2),
                      torch.linspace(0,1,20,device=x.device)[None,None,:,None,None].expand_as(risk)],-1)
    ratio=((gap+1e-11)/(risk+1e-11)).log().clamp(-16,16)
    return feat,ratio,h


class Bridge(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.net=nn.Sequential(nn.Linear(10,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,feat,ratio):
        if self.arm=='no_backtest':
            feat=feat.clone();feat[...,6]=0.;ratio=feat[...,5]
        a,nu=self.net(feat).unbind(-1)
        if self.arm=='free':return a.sigmoid()
        # A positive, learned exponent bounds the influence of a discrepant reference.
        return (a-(.5+torch.nn.functional.softplus(nu))*ratio).sigmoid()


@torch.no_grad()
def prepare(role,labels):
    x,q,y,rows=batch(role);m=restore_parts('learned_risk',42)
    out={}
    for l,kind in enumerate(labels):
        ff=[];gg=[];bb=[];targets=[];units=[]
        for j in range(0,len(x),5):
            h,qq,t=recorded_view(x[j:j+5],q[j:j+5],y[j:j+5],kind.split('_')[0],torch.Generator(device='cuda').manual_seed(93823+87*l+j))
            f,r,p=history_gate_inputs(m,h,qq)
            a=patch((p-t)[:,:,None]).squeeze(-2);d=patch((qq-p)[:,:,None]).squeeze(-2)
            gram=torch.stack((a.square().mean(-1),(a*d).mean(-1),d.square().mean(-1)),-1)
            baselines=torch.stack([(k-t).square().flatten(1).mean(1) for k in [qq,h.mean(2,keepdim=True),h[:,:,-1:]]],1)
            units.append((h-h.mean(2,keepdim=True)).square().flatten(1).mean(1)+.000004)
            ff.append(f);gg.append(r);bb.append(gram);targets.append(baselines)
        out[kind]=tuple(torch.cat(arr) for arr in [ff,gg,bb,targets,units])
    return out,rows


def losses(net,data,ix):
    f,r,g,_,u=(a[ix] for a in data);w=net(f,r)
    return (g[...,0]+2*w*g[...,1]+w.square()*g[...,2]).flatten(1).mean(1),u


@torch.no_grad()
def val(net,va,meta):
    av=[]
    for kind,data in va.items():
        scores=torch.cat([losses(net,data,ix)[0] for ix in np.array_split(np.arange(len(meta)),8)])
        t=pd.DataFrame(meta).join(pd.DataFrame(data[3].cpu().numpy(),columns=['q','m','l'])).assign(p=scores.cpu().numpy()).groupby(['re','file']).mean(numeric_only=True).groupby('re').mean()
        av.append(float((t.p/(t.q if kind=='nominal' else t[['q','m','l']].min(1))).mean()))
    return av


def train(arms,seeds,steps):
    device();tr,meta=prepare('fit',['nominal','train_a','train_b']);va,vm=prepare('source_selection',['nominal','slow','noise'])
    for seed in seeds:
        rng=np.random.default_rng(seed);idx=rng.choice(len(meta),(steps,8),p=probability(meta));kinds=rng.choice(list(tr),steps,p=[.5,.25,.25])
        for arm in arms:
            torch.manual_seed(seed);m=Bridge(arm).cuda();op=torch.optim.AdamW(m.parameters(),lr=.002);best=float('inf');logs=[]
            for k in range(steps+1):
                v=None
                if k%150==0 or k==steps:
                    v=val(m,va,vm);crit=float(np.array([.5,.25,.25])@np.log(v))
                    if crit<best:
                        best=crit;torch.save(dict(weights=m.state_dict(),step=k,score=v),ROOT/f'bridge_{arm}_{seed}.pt')
                if k==steps:logs.append(dict(step=k,nominal=v[0],slow=v[1],noise=v[2]));break
                loss,u=losses(m,tr[kinds[k]],idx[k]);l=(loss/u).mean();op.param_groups[0]['lr']=.002 if k<1600 else .0005
                op.zero_grad(set_to_none=True);l.backward();g=nn.utils.clip_grad_norm_(m.parameters(),2);op.step()
                logs.append(dict(step=k,loss=float(l),grad=float(g),nominal=v[0] if v else None,slow=v[1] if v else None,noise=v[2] if v else None))
            pd.DataFrame(logs).to_csv(ROOT/f'bridge_{arm}_{seed}.csv',index=False);print(arm,seed,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['bounded','free','no_backtest']);p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--steps',type=int,default=2400)
    a=p.parse_args();train(a.arms,a.seeds,a.steps)
