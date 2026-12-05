"""Score fixed heads. Point, single-member and iid joint performance stay separate."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from budget_lib import WidthVelocity,restored as wide_restore
from campaign_tables import paired
from common import legal
from evaluate_v2 import Evaluator
from fit_state import device
from law import Law
from point import Local
from queries import query,proxy
from scoring import empirical_crps
from state_data import file_hash
from transfer import point_metrics
from transport import draw
from external_data import CACHE,ROOT
from mean.mean_model import restore


def wide_models():
    nets={42:wide_restore('correlated',72,'full',4800)}
    for seed,folder in [(43,ROOT.parent/'residual_campaign'),(44,ROOT.parent/'residual_campaign/wide_confirmation')]:
        m=WidthVelocity(72).cuda().eval()
        m.load_state_dict(torch.load(folder/f'budget_correlated_72_full_seed{seed}_4800.pt')['weights']);nets[seed]=m
    return nets


def scalar32(ev,meta,s,e,rng):
    q=query(e);cdf=ev.stat['scalar_cdf'].T.contiguous()
    uniform=torch.rand(6,32*len(s),device=s.device,generator=rng)
    loc=torch.searchsorted(cdf,uniform).clamp_max(cdf.shape[1]-1)
    draws=ev.stat['scalar_values'].T.gather(1,loc).reshape(6,32,len(s)).permute(1,2,0)*proxy(s)
    lo,hi=torch.quantile(draws,draws.new_tensor([.05,.95]),dim=0)
    ev.scores(meta,'scalar32',32,q,empirical_crps(draws,q),lo,hi)


def point_rows(meta,name,pred,y,v):
    ret=point_metrics(meta,name,pred,y,v)
    err=pred-y
    extra=[dict(lag1=float(i.diff(dim=1).square().mean()),lag4=float((i[:,4:]-i[:,:-4]).square().mean())) for i in err]
    for i,row in enumerate(ret):row.update(extra[i//20])
    return ret


@torch.inference_mode()
def run(phase):
    device();cache=CACHE/phase
    manifest=json.loads((ROOT/f'{phase}_cache.json').read_text())
    freeze=json.loads((ROOT/f'freeze_{phase}.json').read_text())
    for p,h in freeze['weights'].items():assert file_hash(ROOT/p)==h,p
    seeds=[42,43,44];nets=wide_models()
    standard={seed:restore('standard',seed,'selected' if seed==42 else 2250) for seed in seeds}
    controls={a:restore(a,42,'selected' if a=='physical' else 2250) for a in ['physical','weight_shuffled','weight_site','weight_window','standard_noscale']}
    diff=Local('difference').cuda().eval();diff.load_state_dict(torch.load(ROOT.parent/'residual_joint_law/difference.pt')['weights'])
    ev=Evaluator('custom');law=ev.priors['separable']
    point=[];singles=[]
    for j,r in enumerate(manifest['records']):
        f=cache/r['cache'];assert file_hash(f)==r['sha256']
        d=torch.load(f,map_location='cuda')
        for reference in ['direct','native','fno']:
            b=d['fno'] if reference=='fno' else d['b']
            v=d['v'] if reference=='direct' else b
            z=legal(d['x'],b,v);e=d['y']-v;s=law.scale(z)
            meta=[dict(split=r['domain'],reference=reference,group=r['group'],file=r['file'],origin=o) for o in r['origins']]
            def rng():return torch.Generator(device='cuda').manual_seed(54819+j)
            fields={'native':b,'centre':v,'difference':v+diff(z)}
            if reference=='direct': fields.update(linear=d['linear'],simple=d['simple'])
            for name,net in controls.items():fields[name]=v+net.location(z,torch.ones_like(s) if name=='standard_noscale' else s)
            noise=law.sample(s,32,rng())
            for seed in seeds:
                m=standard[seed].location(z,s)
                fields[f'standard_{seed}']=v+m
                path=draw(nets[seed],z,s,noise,4)
                pair=draw(nets[seed],z,s,-noise[:16],4)
                fields[f'wide32_{seed}']=v+(path[:16]+pair).mean(0)/2
                fields[f'wide8_{seed}']=v+(path[:4]+pair[:4]).mean(0)/2
                if seed==42:
                    ev.ensemble(meta,'wide_iid32',path,e,[32]);ev.ensemble(meta,'precision_location_gaussian',noise+m,e,[32])
                    ev.ensemble(meta,'difference_location_gaussian',noise+diff(z),e,[32])
                    for name,vv in [('wide',path),('separable',noise),('precision_location_gaussian',noise+m)]:
                        err=(vv[0]-e).square().flatten(1).mean(1)
                        singles.extend(dict(**row,arm=name,single_mse=x) for row,x in zip(meta,err.tolist()))
            ev.scalar(meta,s,e);scalar32(ev,meta,s,e,rng())
            ev.ensemble(meta,'separable',noise,e,[32])
            ev.ensemble(meta,'axis_pair',ev.priors['joint'].sample(s,32,rng()),e,[32])
            if phase=='reserve':
                from reserve_method import predict_reserved
                fields.update(predict_reserved(d,z,b,v,s,reference))
            for name,pred in fields.items(): point.extend(point_rows(meta,name,pred,d['y'],v))
    for name,records in [('point',point),('queries',ev.out),('fields',ev.fields),('single',singles)]:
        pd.DataFrame(records).to_csv(ROOT/f'{phase}_{name}.csv.gz',index=False)


def tables(phase):
    d=pd.read_csv(ROOT/f'{phase}_point.csv.gz')
    for prefix in ['standard','wide32','wide8']:
        d=pd.concat([d,d[d.arm.isin([prefix+'_'+str(s) for s in [42,43,44]])].assign(arm=prefix)])
    out=[]
    for key,g in d.groupby(['split','reference']):
        for grouping in ['file','group']:
            for segment,sl in [('all',g),('first',g[g.lead==1]),('first5',g[g.lead<=5]),('last5',g[g.lead>15])]:
                for metric in (['mse','dynamic','mean_field','lag1','lag4'] if segment=='all' else ['mse']):
                    a=sl.groupby(['file','group','arm'])[metric].mean().reset_index().groupby([grouping,'arm'])[metric].mean().unstack()
                    names=['standard','standard_42','standard_43','standard_44','standard_noscale']
                    if phase=='reserve':names+=sorted(c for c in a if c.startswith('reserved_'))
                    for c in names:
                        for baseline in ['native','centre','simple','linear','difference','physical','wide8','wide32','weight_site','weight_shuffled','weight_window','standard']:
                            if c in a and baseline in a and c!=baseline:
                                out.append(dict(split=key[0],reference=key[1],grouping=grouping,segment=segment,metric=metric,arm=c,baseline=baseline,**paired(a[c],a[baseline])))
    pd.DataFrame(out).to_csv(ROOT/f'{phase}_point_pairs.csv',index=False)
    d=pd.read_csv(ROOT/f'{phase}_queries.csv.gz')
    out=[]
    for subset,g0 in [('all',d),('Q1-3',d[d['query']<=3]),('Q4-5',d[d['query'].between(4,5)]),('Q6',d[d['query']==6])]:
        for keys,g in g0.groupby(['split','reference']):
            for metric in ['normalized_crps','pin95','cov90','width90']:
                a=g.groupby(['file','arm'])[metric].mean().unstack()
                for name in ['precision_location_gaussian','wide_iid32']:
                    for base in ['separable','axis_pair','wide_iid32','scalar32','scalar_empirical','difference_location_gaussian']:
                        if name==base:continue
                        if metric=='cov90' and (a[base]==0).any():
                            out.append(dict(split=keys[0],reference=keys[1],subset=subset,metric=metric,arm=name,baseline=base,candidate=a[name].mean(),comparator=a[base].mean()));continue
                        out.append(dict(split=keys[0],reference=keys[1],subset=subset,metric=metric,arm=name,baseline=base,**paired(a[name],a[base])))
    pd.DataFrame(out).to_csv(ROOT/f'{phase}_query_pairs.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['confirm','reserve']);p.add_argument('--tables-only',action='store_true')
    a=p.parse_args()
    if not a.tables_only:run(a.phase)
    tables(a.phase)
