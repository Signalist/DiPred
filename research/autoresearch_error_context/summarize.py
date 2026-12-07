"""All final numerical tables derive from window scoring, never from handwritten aggregates."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from registry import ROOT,read,save,sha
from scores import paired,QUERIES

OUT=ROOT/'tables'
OUT.mkdir(exist_ok=True)
LOCKED=ROOT/'runs/locked'
ROLES=['validation','outer','old_panel','fresh']
CONTRASTS=[('affine_signed','affine'),('affine_signed','affine_mask'),('affine_mask','affine'),
    ('skill','activity'),('signed','drift'),('signed','history_only'),('affine_signed','history_only'),
    ('affine_signed','simple_refit'),('affine_signed','inverse'),('affine_signed','flow_a32'),
    ('affine_signed','direct'),('affine_signed','history'),('affine_signed','fforma')]
RISK=[('center_sep','affine_sep'),('center_sep','ridge_sep'),('prefix_sep','center_sep'),
    ('center_fullcorr','center_sep'),('prefix_fullcorr','prefix_sep'),
    ('center_sep','center_independent'),('center_sep','direct_task'),('center_sep','native_iid32')]
def load(suffix):
    ext='.csv' if suffix=='skill' else '.csv.gz'
    return pd.concat([pd.read_csv(LOCKED/(k+'_'+suffix+ext)).assign(role=k) for k in ROLES],ignore_index=True)
def table(d,keys,metrics,name):
    a=d.groupby(keys,as_index=False)[metrics].mean()
    a.to_csv(OUT/(name+'.csv.gz'),index=False)
    return a
def pair_frame(group,comparisons,metric='mse'):
    p=group.pivot(index=['domain','group','file'],columns='arm',values=metric)
    rows=[]
    for a,b in comparisons:
        stat=paired(p[a],p[b])
        # Cluster-level sensitivity weights whole conditions equally.
        re=p[[a,b]].groupby(['domain','group']).mean()
        cond=paired(re[a],re[b])
        rows.append(dict(arm=a,ref=b,**stat,conditions=cond['n'],condition_gain=cond['gain'],
                        condition_lo=cond['lo'],condition_hi=cond['hi']))
    return rows
def main():
    lineage=pd.read_csv(ROOT/'lineage.csv')
    keys=['role','domain','group','file','arm']
    pt=load('point').merge(lineage[['role','domain','file','unique']],on=['role','domain','file'],validate='many_to_one')
    pc=['mse','mean_field','dynamic','u','v']+['L%02d'%k for k in range(1,21)]
    ff=table(pt,keys+['unique'],pc,'point_files')
    table(ff,['role','domain','group','arm'],pc,'point_conditions')
    table(ff,['role','domain','arm'],pc,'point_domains')
    rates=table(pt,keys+['rate'],pc,'point_files_rates')
    table(rates,['role','domain','rate','arm'],pc,'point_cadence')
    prob=load('prob').merge(lineage[['role','domain','file','unique']],on=['role','domain','file'],validate='many_to_one')
    dc=['crps','pb05','pb95','coverage','width','below','above','bias']
    pf=table(prob,keys+['query','unique'],dc,'prob_files')
    table(pf,['role','domain','arm','query'],dc,'prob_domains')
    table(pf,['role','domain','group','arm','query'],dc,'prob_conditions')
    pairs=[]; dpairs=[]
    for cohort in ('registered','unique'):
        f=ff if cohort=='registered' else ff[ff.unique]
        q=pf if cohort=='registered' else pf[pf.unique]
        for role,g in f.groupby('role'):
            for dom,d in [('all',g),*g.groupby('domain')]:
                pairs += [dict(role=role,domain=dom,cohort=cohort,**v) for v in pair_frame(d,CONTRASTS)]
        for role,g in q.groupby('role'):
            for dom,d in [('all',g),*g.groupby('domain')]:
                for query,t in [('six',d.groupby(keys,as_index=False)[dc].mean()),*d.groupby('query')]:
                    dpairs += [dict(role=role,domain=dom,query=query,cohort=cohort,**v) for v in pair_frame(t,RISK,'crps')]
    pd.DataFrame(pairs).to_csv(OUT/'point_contrasts.csv',index=False)
    pd.DataFrame(dpairs).to_csv(OUT/'prob_contrasts.csv.gz',index=False)
    sk=load('skill')
    within=[]
    for (role,dom),g in sk.groupby(['role','domain']):
        cols=['observed_adv','future_adv']
        z=g[cols]-g.groupby('file')[cols].transform('mean')
        fc=g.groupby('file')[cols].mean()
        within.append(dict(role=role,domain=dom,files=len(fc),agreement=g.assign(correct=(g.observed_adv*g.future_adv>0)).groupby('file').correct.mean().mean(),
            between_file_spearman=fc.corr(method='spearman').iloc[0,1],within_file_r=z.corr().iloc[0,1]))
    pd.DataFrame(within).to_csv(OUT/'skill_transfer.csv',index=False)
    # Individual cadence contrast; bootstrap whole trajectories, using both starts for each.
    per=[]
    for (role,dom,rate),d in rates.groupby(['role','domain','rate']):
        per.extend(dict(role=role,domain=dom,rate=rate,**a) for a in pair_frame(d,CONTRASTS))
    pd.DataFrame(per).to_csv(OUT/'cadence_contrasts.csv',index=False)
if __name__=='__main__':main()
