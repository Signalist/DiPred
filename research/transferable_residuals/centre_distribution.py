"""Same iid members and fixed marginal variance; change point location or joint dependence."""
import argparse
import json
import sys
import numpy as np
import pandas as pd
import torch
from common import legal
from fit_state import device
from external_data import ROOT,CACHE
from evaluate_v2 import Evaluator
from innovation_dependence import Factors,observed_features,law_load
from score_path_controls import Comparison
from score_locked_panel import scalar32
from state_data import file_hash


@torch.inference_mode()
def run(phase):
    device();ev=Evaluator('case_scores');model=Comparison();law=ev.priors['separable'];obs=law_load().cuda();models={}
    for arm in ['innov','raw','static']:
        m=Factors(arm).cuda().eval();m.load_state_dict(torch.load(ROOT/f'factor_{arm}_42.pt')['weights']);models[arm]=m
    for j,rec in enumerate(json.loads((ROOT/f'{phase}_cache.json').read_text())['records']):
        path=CACHE/phase/rec['cache'];assert file_hash(path)==rec['sha256'];d=torch.load(path,map_location='cuda')
        v=d['v'];forecast=model(d['x'],d['b'],v);z=legal(d['x'],d['b'],v);s=law.scale(z);e=d['y']-v
        meta=[dict(split=rec['domain'],file=rec['file'],group=rec['group'],origin=o) for o in rec['origins']]
        gen=lambda:torch.Generator(device='cuda').manual_seed(54819+j)
        fields=law.sample(s,32,gen())
        for k in ['strong','biv_42','anchor_42','forecast_law_42','direct_residual_42']:
            m=forecast[k]-v;ev.ensemble(meta,k,fields+m,e,[32])
        ev.scalar(meta,s,e);scalar32(ev,meta,s,e,gen())
        h,raw=observed_features(z,obs);mix=torch.randn((32,len(s),4),device='cuda',generator=torch.Generator(device='cuda').manual_seed(567123+j))
        for arm,net in models.items():
            f,a=net(h if arm=='innov' else raw);a=a[:,None,None,None,None]
            shape=(1-a).sqrt()*fields + a.sqrt()*s*torch.einsum('snk,nkctyx->snctyx',mix,f)
            ev.ensemble(meta,'factor_'+arm,shape+(forecast['biv_42']-v),e,[32])
        ev.ensemble(meta,'biv_pair_axis',ev.priors['joint'].sample(s,32,gen())+(forecast['biv_42']-v),e,[32])
    for name,r in [('queries',ev.out),('fields',ev.fields)]:
        pd.DataFrame(r).to_csv(ROOT/f'{phase}_mechanism_{name}.csv.gz',index=False)
    d=pd.DataFrame(ev.out);o=[]
    for family,block in [('all',d),('Q1-3',d[d['query']<=3]),('Q4-5',d[d['query'].between(4,5)]),('Q6',d[d['query']==6])]:
        tab=block.groupby(['split','file','arm'])[['normalized_crps','pin95','width90','cov90']].mean().groupby(['split','arm']).mean().reset_index()
        o.append(tab.assign(family=family))
    pd.concat(o).to_csv(ROOT/f'{phase}_mechanism_query_summary.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phases',nargs='+');a=p.parse_args()
    for phase in a.phases:run(phase)
