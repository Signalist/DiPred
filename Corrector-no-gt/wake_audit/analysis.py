"""Aggregate seeds, origins and same-Re files before contrasts, retaining individual conditions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .engines import ROOT

OUT=ROOT/'results'
def condition_scores(d, extra=()):
    keys=['cohort','condition','file','lo','hi','arm']+list(extra)
    a=d.groupby(keys,dropna=False)[['mse','truth','change','cross','change_dc','cross_dc']].mean()
    return a.groupby(level=[k for k in keys if k!='file']).mean().reset_index()

def interval(c,b):
    c=np.asarray(c);b=np.asarray(b)
    idx=np.random.default_rng(20261201).integers(len(c),size=(12000,len(c)))
    boot=100*(1-c[idx].mean(1)/b[idx].mean(1))
    return dict(mse=c.mean(),base_mse=b.mean(),gain=100*(1-c.mean()/b.mean()),wins=int((c<b).sum()),conditions=len(c),
                low=np.quantile(boot,.0125),high=np.quantile(boot,.9875))

def assess(include_sealed):
    tags=['forced_dev','forced_test','historical']+(['sealed'] if include_sealed else [])
    d=pd.concat([pd.read_csv(OUT/f'eval_{t}.csv.gz',dtype={'condition':str}) for t in tags],ignore_index=True)
    c=condition_scores(d)
    np.testing.assert_allclose(c.mse,c.truth+c.change-2*c.cross,rtol=1e-7,atol=2e-11)
    c.to_csv(OUT/'by_condition.csv.gz',index=False);rows=[]
    for (tag,lo,hi),g in c.groupby(['cohort','lo','hi']):
        mat=g.pivot(index='condition',columns='arm',values='mse')
        for arm in mat.columns:
            for base in ('mean','full','reference','anchor','small','open','matched_open','local_handoff','handoff'):
                rows.append(dict(cohort=tag,lo=lo,hi=hi,arm=arm,against=base,**interval(mat[arm],mat[base])))
    comp=pd.DataFrame(rows);comp.to_csv(OUT/'comparisons.csv.gz',index=False)
    clock=[]
    for tag in ['forced_dev','forced_test']+(['sealed'] if include_sealed else []):
        df=pd.read_csv(OUT/f'clock_{tag}.csv.gz',dtype={'condition':str})
        a=df.groupby(['condition','file','stride','span','history','future']).mse.mean().groupby(level=[0,2,3,4,5]).mean().unstack([3,4])
        for (s,span),b in a.groupby(level=['stride','span']):
            for h,f,bh,bf in [('physical','physical','index','index'),('physical','index','index','index'),
                              ('index','physical','index','index'),('physical','physical','index','physical'),
                              ('physical','physical','physical','index')]:
                clock.append(dict(cohort=tag,stride=s,span=span,history=h,future=f,base_history=bh,base_future=bf,
                                  **interval(b[h,f],b[bh,bf])))
    pd.DataFrame(clock).to_csv(OUT/'clock_contrasts.csv',index=False)
    curve=pd.read_csv(OUT/'curve_accuracy.csv.gz')
    agg=curve.groupby(['tag','condition','file','arm']).mean(numeric_only=True).groupby(level=[0,1,3]).mean().groupby(level=[0,2]).mean().reset_index()
    lat=pd.read_csv(OUT/'latency_samples.csv.gz')
    perf=lat.groupby(['arm','horizon']).agg(p50_ms=('seconds',lambda a:1000*np.median(a)),p95_ms=('seconds',lambda a:1000*np.quantile(a,.95)),
        mean_calls=('calls','mean'),p95_calls=('calls',lambda a:np.quantile(a,.95)),assets_bytes=('weights_bytes','first'),
        cold_ms=('cold_seconds',lambda a:1000*np.median(a)),host_output_bytes=('output_bytes','first')).reset_index()
    combined=agg.rename(columns={'calls':'calls_for_1200_frame_accuracy_run'}).merge(perf,on='arm',validate='many_to_many')
    combined['mse_at_measured_horizon']=np.where(combined.horizon==200,combined.mse200,combined.mse1200)
    combined.to_csv(OUT/'accuracy_cost_curve.csv',index=False)
    return comp

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sealed',action='store_true');a=p.parse_args();assess(a.sealed)
