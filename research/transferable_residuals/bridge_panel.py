"""Single-reference mixture over a frozen history centre and an issued DiPred-BIV point."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from common import legal
from external_data import ROOT,CACHE
from fit_state import device
from law import Law
from mean.mean_model import restore
from physical_metrics import rows
from state_data import file_hash
from campaign_tables import paired
from history_bridge import Bridge,restore_parts,history_gate_inputs
from evaluate_v2 import Evaluator


class GateForecast:
    def __init__(self,seeds=(42,43,44)):
        self.hist=restore_parts('learned_risk',42)
        self.biv=restore('biv',42,2250);self.scale=Law('separable');self.nets={}
        for seed in seeds:
            for arm in ['bounded','free','no_backtest']:
                net=Bridge(arm).cuda().eval();net.load_state_dict(torch.load(ROOT/f'bridge_{arm}_{seed}.pt')['weights']);self.nets[f'{arm}_{seed}']=net

    def __call__(self,x,b,v):
        z=legal(x,b,v);s=self.scale.scale(z);q=v+self.biv.location(z,s)
        f,ratio,h=history_gate_inputs(self.hist,x,q)
        out=dict(history=h,biv=q,strong=v,native=b,mean=x.mean(2,keepdim=True).expand_as(q),last=x[:,:,-1:].expand_as(q))
        for name,net in self.nets.items():
            w=net(f,ratio).repeat_interleave(8,-2).repeat_interleave(8,-1);out[name]=torch.lerp(h,q,w)
        return out,s


@torch.inference_mode()
def run(phase,seeds,distribution):
    device();net=GateForecast(seeds);out=[]
    ev=Evaluator('bridge') if distribution else None
    for j,r in enumerate(json.loads((ROOT/f'{phase}_cache.json').read_text())['records']):
        f=CACHE/phase/r['cache'];assert file_hash(f)==r['sha256'];d=torch.load(f,map_location='cuda')
        preds,s=net(d['x'],d['b'],d['v']);preds.update(simple=d['simple'],linear=d['linear'])
        meta=[dict(split=r['domain'],group=r['group'],file=r['file'],origin=o) for o in r['origins']]
        for arm,p in preds.items():out+=rows(meta,arm,p,d['y'],d['v'])
        if ev:
            field=net.scale.sample(s,32,torch.Generator(device='cuda').manual_seed(54819+j));e=d['y']-d['v']
            ev.scalar(meta,s,e)
            for n in ['bounded_42','biv','history','strong']:
                ev.ensemble(meta,n,field+(preds[n]-d['v']),e,[32])
    if ev:
        for suffix,tab in [('queries',ev.out),('fields',ev.fields)]:pd.DataFrame(tab).to_csv(ROOT/f'{phase}_bridge_{suffix}.csv.gz',index=False)
    df=pd.DataFrame(out);df.to_csv(ROOT/f'{phase}_bridge_leads.csv.gz',index=False)
    roots=['bounded','free','no_backtest']
    raw=pd.concat([df,*[df[df.arm.isin([f'{n}_{i}' for i in seeds])].assign(arm=n) for n in roots]])
    raw.groupby(['split','file','arm'])[['mse','dynamic','mean_field','lag1','lag4','fluct_corr']].mean().groupby(['split','arm']).mean().to_csv(ROOT/f'{phase}_bridge_scores.csv')
    tables=[]
    for domain,g in raw.groupby('split'):
        for metric in ['mse','dynamic','mean_field','lag1','lag4']:
            z=g.groupby(['file','arm'])[metric].mean().unstack()
            for arm in ['bounded','free','history','no_backtest']:
                for b in ['history','biv','strong','native','simple','linear','last','mean','no_backtest','free']:
                    if b!=arm:tables.append(dict(split=domain,arm=arm,baseline=b,metric=metric,**paired(z[arm],z[b])))
    pd.DataFrame(tables).to_csv(ROOT/f'{phase}_bridge_pairs.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phases',nargs='+');p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);p.add_argument('--distribution',action='store_true')
    a=p.parse_args()
    for ph in a.phases:run(ph,a.seeds,a.distribution)
