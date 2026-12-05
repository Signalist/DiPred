"""Matched path learners, fully supervised SimpleRes and legal pre-issue controls."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import legal
from fit_state import device,restored
from state_data import file_hash,OUT,UNIT
from law import Law
from mean.mean_model import restore
from external_data import ROOT,CACHE
from physical_metrics import rows
from campaign_tables import paired
from path_training import Evolution,output,physical

sys.path.insert(0,str(ROOT/'utility'))
from biv_anchored import BIVAnchored
from hindcast_gate import HindcastGate


class Comparison:
    def __init__(self):
        self.nets={}
        for seed in (42,43,44):
            group=dict(biv=restore('biv',seed,2250),anchor=BIVAnchored('evolution',seed),gate=HindcastGate('skill',seed),
                       proxy=HindcastGate('proxy',seed),kinematic=BIVAnchored('kinematic',seed),linear_defect=BIVAnchored('linear',seed))
            for arm in ['forecast_law','direct_residual']:
                model=Evolution().cuda().eval()
                model.load_state_dict(torch.load(ROOT/f'path_{arm}_{seed}.pt')['weights'])
                coef=json.loads((ROOT/f'path_{arm}_{seed}_coeff.json').read_text())
                group[arm]=(model,coef)
            self.nets[seed]=group
        self.law=Law('separable')
        self.simple=restored('simple_fit',42)
        norm=json.loads((OUT/'cache.json').read_text())['normalization']
        self.mean=torch.tensor(norm['mean'],device='cuda').reshape(1,2,1,1,1);self.sd=torch.tensor(norm['std'],device='cuda').reshape_as(self.mean)

    def __call__(self,x,b,v):
        z=legal(x,b,v);s=self.law.scale(z);out={'strong':v,'native':b}
        out['simple_refit']=b+UNIT*self.simple.encoder((x-self.mean)/self.sd,(b-self.mean)/self.sd)
        for seed,g in self.nets.items():
            w=g['biv'].location(z,s)
            for name,net in g.items():
                if name=='biv':value=w
                elif isinstance(net,tuple):value=physical(w,output(net[0],name,z,w),net[1])
                else:value=net(z,s,w)
                out[f'{name}_{seed}']=v+value
        return out


def comparisons(df):
    names=['biv','anchor','gate','proxy','forecast_law','direct_residual','kinematic','linear_defect']
    data=pd.concat([df]+[df[df.arm.isin([f'{n}_{i}' for i in (42,43,44)])].assign(arm=n) for n in names])
    out=[]
    for (domain,unit),block in [( (domain,unit),group) for domain,group in data.groupby('split') for unit in ('file','group')]:
        for metric in ['mse','dynamic','mean_field','lag1','lag4']:
            z=block.groupby(['file','group','arm'])[metric].mean().reset_index().groupby([unit,'arm'])[metric].mean().unstack()
            for c in ['anchor','forecast_law','direct_residual','gate']:
                for b in ['biv','strong','simple','simple_refit','linear','native','kinematic','linear_defect','anchor','direct_residual','forecast_law','proxy']:
                    if b!=c:out.append(dict(split=domain,unit=unit,arm=c,baseline=b,metric=metric,**paired(z[c],z[b])))
    return pd.DataFrame(out)


@torch.inference_mode()
def run(phase):
    device();model=Comparison();result=[]
    for r in json.loads((ROOT/f'{phase}_cache.json').read_text())['records']:
        f=CACHE/phase/r['cache'];assert file_hash(f)==r['sha256']
        d=torch.load(f,map_location='cuda')
        forecasts=model(d['x'],d['b'],d['v'])
        forecasts.update(simple=d['simple'],linear=d['linear'])
        meta=[dict(split=r['domain'],group=r['group'],file=r['file'],origin=o) for o in r['origins']]
        for k,value in forecasts.items():result+=rows(meta,k,value,d['y'],d['v'])
    df=pd.DataFrame(result);df.to_csv(ROOT/f'{phase}_path_leads.csv.gz',index=False)
    comparisons(df).to_csv(ROOT/f'{phase}_path_pairs.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['confirm','reserve','foil']);run(p.parse_args().phase)
