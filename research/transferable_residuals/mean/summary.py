"""File-paired uncertainty stratified by the three whole source Reynolds conditions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent

def pair(left,right):
    aligned=pd.concat([left.rename('ref'),right.rename('score')],axis=1,join='inner').sort_index()
    stats=aligned.groupby(level=0).mean()
    point=100*(1-stats.score.mean()/stats.ref.mean())
    each=100*(1-stats.score/stats.ref)
    rng=np.random.default_rng(7168)
    draws=[]
    for _,sub in aligned.groupby(level=0):
        arr=sub.to_numpy()
        ids=rng.integers(0,len(arr),(5000,len(arr)))
        draws.append(arr[ids].mean(1))
    boot=np.stack(draws)
    avg=boot.mean(0)
    a=100*(1-avg[:,1]/avg[:,0])
    b=(100*(1-boot[:,:,1]/boot[:,:,0])).mean(0)
    return dict(ref=stats.ref.mean(),score=stats.score.mean(),gain=point,
         lo=np.quantile(a,.025),hi=np.quantile(a,.975),condition_gain=each.mean(),
         condition_lo=np.quantile(b,.025),condition_hi=np.quantile(b,.975),worst_condition=each.min(),
         wins=int((aligned.score<aligned.ref).sum()),n=len(aligned))

def main():
    data=pd.concat([pd.read_csv(p,dtype={'step':str}) for p in HERE.glob('*_windows.csv.gz') if p.name in
                   ['base_windows.csv.gz','mean_windows.csv.gz','hold_windows.csv.gz']],ignore_index=True)
    index=['model','seed','step','re','file']
    by=data.groupby(index).mean(numeric_only=True)
    pop=pd.read_csv(HERE/'wide_population.csv').groupby(['seed','re','file']).population_mse.mean().reset_index()
    pop['model']='wide_population';pop['step']='4800'
    pop=pop.rename(columns={'population_mse':'mse'}).set_index(index).sort_index()
    m=pd.concat([by[['mse']],pop[['mse']]]).sort_index()
    m.to_csv(HERE/'physical_files.csv')
    rows=[]
    for (tag,seed,step),sub in m.groupby(level=[0,1,2]):
        obs=sub.droplevel([0,1,2]).mse
        refs=[('strong',0,'base'),('spatial',0,'base'),('native',0,'base'),('linear',0,'base'),('simple',0,'base'),
              ('wide_paired32',seed,'4800'),('wide_population',seed,'4800'),('standard',seed,'2250'),
              ('physical',seed,'2250'),('standard_noscale',seed,'2250'),('weight_site',seed,'2250')]
        for group,ss,st in refs:
            if (group,ss,st) not in m.index.droplevel([3,4]):continue
            rows.append(dict(model=tag,seed=seed,step=step,reference=group,reference_step=st,
                         **pair(m.loc[group,ss,st].mse,obs)))
    pd.DataFrame(rows).to_csv(HERE/'paired.csv',index=False)
    by.groupby(level=[0,1,2,3]).mean().to_csv(HERE/'conditions.csv')
    by.groupby(level=[0,1,2]).mean().to_csv(HERE/'diagnostics.csv')
    run=pd.read_json(HERE/'fit_receipts.jsonl',lines=True)
    run.sort_values(['arm','seed']).to_csv(HERE/'training_summary.csv',index=False)
if __name__=='__main__':main()
