"""Learn a categorical forecast preference or compact-support incremental reference weight."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from history_bridge import prepare,val,losses
from external_data import ROOT
from fit_state import device,probability


class Decision(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.net=nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,24),nn.SiLU(),nn.Linear(24,2))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def logits(self,feat,ratio):
        if self.arm=='noprefix':
            feat=feat.clone();feat[...,6]=0.;ratio=feat[...,5]
        a,p=self.net(feat).unbind(-1)
        return a-(.5+F.softplus(p))*ratio

    def forward(self,f,r):
        z=self.logits(f,r)
        if self.arm in ('binary','noprefix'):return (z>=0).to(f.dtype)
        if self.arm=='soft':return z.sigmoid()
        # Two-class sparsemax, with source-learned logits and exact zero influence outside support.
        return ((z+1)/2).clamp(0,1)


def fit(seeds,arms,steps):
    device();tr,meta=prepare('fit',['nominal','train_a','train_b']);va,vm=prepare('source_selection',['nominal','slow','noise'])
    for seed in seeds:
        rng=np.random.default_rng(seed);idx=rng.choice(len(meta),(steps,8),p=probability(meta));kinds=rng.choice(list(tr),steps,p=[.50,.25,.25])
        for arm in arms:
            torch.manual_seed(seed);net=Decision(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0015);best=float('inf');log=[]
            for k in range(steps+1):
                scores=None
                if k%150==0 or k==steps:
                    scores=val(net,va,vm);crit=float(np.array([.5,.25,.25])@np.log(scores))
                    if crit<best:
                        best=crit;torch.save(dict(weights=net.state_dict(),source=scores,step=k),ROOT/f'abstain_{arm}_{seed}.pt')
                if k==steps:log.append(dict(step=k,nominal=scores[0],slow=scores[1],noise=scores[2]));break
                f,r,g,_,u=[v[idx[k]] for v in tr[kinds[k]]]
                difference=2*g[...,1]+g[...,2]
                if arm in ('binary','noprefix'):
                    preferred=(difference<0).float()
                    discrepancy=difference.abs()/u[:,None,None,None,None]
                    loss=(F.binary_cross_entropy_with_logits(net.logits(f,r),preferred,reduction='none')*discrepancy).mean()
                else:
                    w=net(f,r)
                    loss=((g[...,0]+2*w*g[...,1]+w.square()*g[...,2]).flatten(1).mean(1)/u).mean()
                opt.param_groups[0]['lr']=.0015 if k<1600 else .0004;opt.zero_grad(set_to_none=True);loss.backward();gn=nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
                log.append(dict(step=k,loss=float(loss),grad=float(gn),nominal=scores[0] if scores else None,slow=scores[1] if scores else None,noise=scores[2] if scores else None))
            pd.DataFrame(log).to_csv(ROOT/f'abstain_{arm}_{seed}.csv',index=False);print(arm,seed,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--arms',nargs='+',default=['sparse','soft','binary','noprefix']);p.add_argument('--steps',type=int,default=2400)
    a=p.parse_args();fit(a.seeds,a.arms,a.steps)
