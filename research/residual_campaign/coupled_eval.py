"""Score frozen generators; every field member is used for every query."""
import argparse
import json
import time
import pandas as pd
import numpy as np
import torch
from common import load
from coupled_model import ROOT, MixedPrior, load_generator
from evaluate_v2 import Evaluator
from fit_state import device
from law import pin
from queries import ROOT as OLD


@torch.inference_mode()
def evaluate(arms,seed,roles):
    device()
    prior=MixedPrior()
    stat=torch.load(OLD/'audit_scalar.pt',map_location='cuda')
    nets={arm:load_generator(arm,seed) for arm in arms if arm!='mixed'}
    scorer=Evaluator.__new__(Evaluator)
    scorer.stat=stat
    for role in roles:
        data=load(role)
        for arm in arms:
            scorer.out,scorer.fields=[],[]
            other=[]
            fram=[]
            for j in range(0,len(data['rows']),2):
                ix=slice(j,j+2)
                z,e=[data[k][ix].cuda() for k in ('z','e')]
                s=prior.law.scale(z)
                rng=torch.Generator(device='cuda').manual_seed(15004+j)
                ez=prior.sample(s,64,rng)
                d=ez if arm=='mixed' else nets[arm].sample(z,s,ez)
                meta=[dict(split=role,**r) for r in data['rows'][ix]]
                scorer.ensemble(meta,arm,d,e,[8,32,64])
                pred=d[:32].mean(0)
                var=d[:32].var(0)
                m=d[:32]/s
                p95=torch.quantile(m,.95,dim=0)
                for n,r in enumerate(meta):
                    other.append(dict(**r,arm=arm,seed=seed,members=32,
                        mean_sample_variance=var[n].mean().item(),
                        mean_mse_mc_adjust=((pred[n]-e[n]).square().mean()-var[n].mean()/32).item(),
                        std_marginal_pin95=pin(e[n]/s[n],p95[n]).mean().item(),
                        std_coverage95=(e[n]/s[n]<=p95[n]).float().mean().item()))
                    err=pred[n]-e[n]
                    for t, mse in enumerate(err.square().mean((0,2,3)).tolist(),1):
                        fram.append(dict(**r,arm=arm,seed=seed,members=32,frame=t,mse=mse))
            key=f'coupled_{arm}_{seed}_{role}'
            for tag,arr in [('queries',scorer.out),('fields',scorer.fields),('diagnostics',other),('frames',fram)]:
                pd.DataFrame(arr).to_csv(ROOT/f'{key}_{tag}.csv.gz',index=False)
            print(key,'scored',len(data['rows']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=['mixed','haar','pixels'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--roles',nargs='+',default=['source_selection','development','historical'])
    a=p.parse_args()
    evaluate(a.arms,a.seed,a.roles)
