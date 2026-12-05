"""Independent fixed-centre controls and training-variance conditions on an issued panel."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from campaign_tables import paired
from common import legal
from external_data import ROOT,CACHE
from fit_state import device
from law import Law
from mean.mean_model import restore
from state_data import file_hash
from covariance import restore_gls

sys.path.insert(0,str(ROOT/'utility'))
from biv_anchored import BIVAnchored
from biv_defect import BIVReadout

SEEDS=(42,43,44)
NAMES=['standard','biv','cf_var','anchor','linear_defect','kinematic','six','shrink']


class Mechanisms:
    def __init__(self):
        self.scale=Law('separable')
        self.model={}
        for seed in SEEDS:
            self.model[seed]=dict(
                biv=restore('biv',seed,2250),cf_var=restore('cf_var',seed,2250),
                standard=restore('standard',seed,'selected' if seed==42 else 2250),
                anchor=BIVAnchored('evolution',seed),linear_defect=BIVAnchored('linear',seed),
                kinematic=BIVAnchored('kinematic',seed),six=BIVReadout('evolution',seed),shrink=BIVReadout('shrink',seed))
        self.mass={key:restore(key,42,2250) for key in ['cf_file','cf_global','cf_condition','cf_var_pool','standard_noscale']}
        self.gls={arm:restore_gls(arm) for arm in ['biv','total','within','permuted']}

    def __call__(self,x,b,v):
        z=legal(x,b,v);s=self.scale.scale(z);out=dict(strong=v,native=b)
        for seed,nets in self.model.items():
            w=nets['biv'].location(z,s)
            for name,m in nets.items():
                if name=='biv':increment=w
                elif name in ('standard','cf_var'):increment=m.location(z,s)
                else:increment=m(z,s,w)
                out[f'{name}_{seed}']=v+increment
        for name,m in self.mass.items():out[name]=v+m.location(z,torch.ones_like(s))
        for name,m in self.gls.items():out['gls_'+name]=v+m.location(z,s)
        return out


def rows(meta,name,pred,y,v):
    err=pred-y;inc=pred-v
    time_mean=err.mean(2,keepdim=True);ms=lambda x:x.square().mean((1,2,3,4))
    fluct=pred-pred.mean(2,keepdim=True);target=y-y.mean(2,keepdim=True)
    pe,te=ms(fluct),ms(target)
    per_window=torch.stack([ms(time_mean),ms(err-time_mean),ms(err.diff(dim=2)),ms(err[:,:,4:]-err[:,:,:-4]),
                            pe,te,(fluct*target).mean((1,2,3,4))/(pe*te).clamp_min(1.e-28).sqrt(),
                            ms(inc),(inc*(y-v)).mean((1,2,3,4))],1)
    all_stats=torch.cat((per_window,err.square().mean((1,3,4))),1).cpu().numpy()
    names=['mean_field','dynamic','lag1','lag4','fluctuation','target_fluctuation','fluct_corr','energy','dot']
    out=[]
    for rec,vec in zip(meta,all_stats):
        record=dict(**rec,arm=name,**dict(zip(names,vec[:9])))
        out.extend(dict(**record,lead=i+1,mse=a) for i,a in enumerate(vec[9:]))
    return out


@torch.inference_mode()
def run(phase):
    device();lock=json.loads((ROOT/'freeze_reserve.json').read_text())
    for name,h in lock['weights'].items():assert file_hash(ROOT/name)==h,name
    model=Mechanisms();out=[]
    for r in json.loads((ROOT/f'{phase}_cache.json').read_text())['records']:
        f=CACHE/phase/r['cache'];assert file_hash(f)==r['sha256']
        d=torch.load(f,map_location='cuda')
        preds=model(d['x'],d['b'],d['v'])
        preds.update(linear=d['linear'],simple=d['simple'])
        info=[dict(split=r['domain'],group=r['group'],file=r['file'],origin=o) for o in r['origins']]
        for name,pred in preds.items():out.extend(rows(info,name,pred,d['y'],d['v']))
    table=pd.DataFrame(out);table.to_csv(ROOT/f'{phase}_mechanism_leads.csv.gz',index=False)
    tables(phase,table)


def tables(phase,raw):
    data=pd.concat([raw]+[raw[raw.arm.isin([f'{n}_{i}' for i in SEEDS])].assign(arm=n) for n in NAMES])
    result=[]
    for (domain),block in data.groupby('split'):
        for unit in ['file','group']:
            for segment,tail in [('all',block),('first',block[block.lead==1]),('first5',block[block.lead<=5]),('last5',block[block.lead>15])]:
                for metric in (['mse','mean_field','dynamic','lag1','lag4'] if segment=='all' else ['mse']):
                    byfile=tail.groupby(['file','group','arm'])[metric].mean().reset_index()
                    a=byfile.groupby([unit,'arm'])[metric].mean().unstack()
                    for name,bases in {'anchor':['biv','linear_defect','kinematic','six','strong','simple','linear','native','cf_var','shrink'],
                                       'six':['biv','strong'],'cf_var':['standard','biv','cf_file','cf_global','cf_condition','cf_var_pool','standard_noscale','strong','simple','linear','native'],
                                       'biv':['standard','strong','simple','linear','native'],
                                       'gls_within':['gls_biv','gls_permuted','gls_total','biv','strong']}.items():
                        for base in bases:result.append(dict(split=domain,grouping=unit,arm=name,baseline=base,segment=segment,metric=metric,**paired(a[name],a[base])))
    pd.DataFrame(result).to_csv(ROOT/f'{phase}_mechanism_pairs.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['confirm','reserve']);run(p.parse_args().phase)
