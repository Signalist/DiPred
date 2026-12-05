"""Aligned comparisons of the prospectively frozen issue heads and retrospective diagnostic state."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from campaign_tables import paired
ROOT=Path(__file__).resolve().parent

def read(phase,family,names):
    x=pd.read_csv(ROOT/f'{phase}_{family}_leads.csv.gz')
    if 'reference' in x:x=x[x.reference=='direct']
    x['arm']=x.arm.str.replace(r'_\d+$','',regex=True)
    x=x[x.arm.isin(names)].copy()
    return x.groupby(['split','group','file','origin','arm','lead'],as_index=False)[['mse','dynamic','mean_field','lag1','lag4','fluctuation','fluct_corr']].mean()

def run(phase):
    primary=read(phase,'registered',['learned_risk','no_backtest','empirical','mean','last','strong','simple','native','linear','phase','biv'])
    signed=read(phase,'direction',['ortho','q_only','history_only','sparse','raw']).replace({'arm':{'history_only':'signed_x_only'}})
    whole=read(phase,'global',['full','x_only','no_risk']).replace({'arm':{'full':'global','no_risk':'global_without','x_only':'global_x_only'}})
    baseline=pd.read_csv(ROOT/f'{phase}_point.csv.gz')
    baseline=baseline[baseline.reference=='direct'].copy()
    baseline.arm=baseline.arm.str.replace(r'_\d+$','',regex=True)
    baseline=baseline[baseline.arm.isin(['wide8','difference','standard'])].groupby(['split','group','file','origin','arm','lead'],as_index=False)[['mse','dynamic','mean_field','lag1','lag4','fluctuation','fluct_corr']].mean()
    raw=pd.concat([primary,signed,whole,baseline],ignore_index=True)
    result=[]
    for domain,g in raw.groupby('split'):
        for segment,part in [('all',g),('first',g[g.lead==1]),('first5',g[g.lead<=5]),('last5',g[g.lead>15])]:
            for metric in (['mse','dynamic','mean_field','lag1','lag4'] if segment=='all' else ['mse']):
                t=part.groupby(['file','arm'])[metric].mean().unstack()
                for cand in ['learned_risk','phase','global','ortho','no_backtest','empirical']:
                    for base in ['native','simple','strong','linear','standard','wide8','difference','biv','mean','last','empirical','no_backtest','learned_risk','global_x_only','global_without','q_only','signed_x_only']:
                        if base!=cand:result.append(dict(split=domain,segment=segment,metric=metric,arm=cand,baseline=base,**paired(t[cand],t[base])))
    pd.DataFrame(result).to_csv(ROOT/f'{phase}_review_pairs.csv',index=False)
    rr=pd.read_csv(ROOT/f'{phase}_radius_windows.csv').rename(columns={'domain':'split'})
    per=raw.groupby(['split','group','file','origin','arm'],as_index=False)[['mse','dynamic']].mean()
    alarms=[];effects=[]
    for kind,rg in rr.groupby('arm'):
        tab=per.merge(rg[['split','file','origin','flag','covered','history_wins']],on=['split','file','origin'],validate='many_to_one')
        if phase=='paired':tab['mode']=tab.split.str.split('_',n=1).str[0];rg=rg.assign(mode=rg.split.str.split('_',n=1).str[0])
        else:tab['mode']='real';rg=rg.assign(mode='real')
        for mode,r in rg.groupby('mode'):
            alarms.append(dict(radius=kind,mode=mode,n=len(r),flag=int(r.flag.sum()),win_if_flag=int((r.history_wins&r.flag).sum()),h_wins=int(r.history_wins.sum()),covered=int(r.covered.sum())))
        for (mode,flag),d in tab.groupby(['mode','flag']):
            for metric in ('mse','dynamic'):
                z=d.groupby(['split','file','arm'])[metric].mean().unstack()
                for base in ['no_backtest','empirical','biv','simple']:
                    effects.append(dict(radius=kind,mode=mode,flag=flag,metric=metric,base=base,**paired(z.learned_risk,z[base])))
    pd.DataFrame(alarms).to_csv(ROOT/f'{phase}_review_alarm.csv',index=False)
    pd.DataFrame(effects).to_csv(ROOT/f'{phase}_review_strata.csv',index=False)
    q=[]
    for family,arms in [('registered',['learned_risk_42','no_backtest_42','biv']),('global',['full_42','x_only_42']),('direction',['ortho_42']),('', ['scalar32','separable','wide_iid32','axis_pair','precision_location_gaussian'])]:
        name=phase+('_'+family if family else '')+'_queries.csv.gz'
        data=pd.read_csv(ROOT/name)
        if 'reference' in data:data=data[data.reference=='direct']
        q.append(data[data.arm.isin(arms)])
    q=pd.concat(q)
    q.groupby(['split','file','arm','query'])[['crps','normalized_crps','pin95','cov90','width90']].mean().groupby(['split','arm','query']).mean().to_csv(ROOT/f'{phase}_review_queries.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase');run(p.parse_args().phase)
