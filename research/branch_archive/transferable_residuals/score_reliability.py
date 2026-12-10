"""Physical accuracy of learned reference weighting and measured history controls."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from common import legal
from fit_state import device
from physical_metrics import rows
from state_data import file_hash
from external_data import CACHE,ROOT
from prefix_reliability import Reliability
from mean.mean_model import restore
from law import Law

@torch.inference_mode()
def run(phases,seeds):
    device();law=Law('separable');direct=restore('biv',42,2250)
    models={}
    for k in ['learned','free','plain','history']:
        for seed in seeds:
            m=Reliability(k).cuda().eval()
            m.load_state_dict(torch.load(ROOT/f'prefix_{k}_{seed}.pt')['weights']);models[f'{k}_{seed}']=m
    for phase in phases:
        points=[]
        for r in json.loads((ROOT/f'{phase}_cache.json').read_text())['records']:
            f=CACHE/phase/r['cache'];assert file_hash(f)==r['sha256'];d=torch.load(f,map_location='cuda')
            x,b,v=d['x'],d['b'],d['v'];z=legal(x,b,v);q=v+direct.location(z,law.scale(z))
            m=x.mean(2,keepdim=True);last=x[:,:,-1:]
            fields=dict(biv=q,mean=m.expand_as(x),last=last.expand_as(x),strong=v,native=b,simple=d['simple'],linear=d['linear'])
            for name,net in models.items():fields[name]=net(x,q)
            info=[dict(phase=phase,split=r['domain'],group=r['group'],file=r['file'],origin=o) for o in r['origins']]
            for name,p in fields.items():points+=rows(info,name,p,d['y'],v)
        df=pd.DataFrame(points);df.to_csv(ROOT/f'{phase}_reliability_leads.csv.gz',index=False)
        df.groupby(['split','arm','file'])[['mse','dynamic','mean_field','lag1','lag4','fluct_corr']].mean().groupby(['split','arm']).mean().to_csv(ROOT/f'{phase}_reliability_scores.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phases',nargs='+');p.add_argument('--seeds',type=int,nargs='+',default=[42]);a=p.parse_args();run(a.phases,a.seeds)
