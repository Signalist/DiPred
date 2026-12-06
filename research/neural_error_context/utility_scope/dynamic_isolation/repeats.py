"""Pair the completed source-only repeats across original files and training seeds."""
from pathlib import Path
import math
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
SEEDS=(42,7,109)
ARMS=('signed','absolute','none')
KEY=['role','domain','file','origin','rate','member']
METRICS=['mse','first','first5','last5']

def main():
    selected={};rows=[]
    for seed in SEEDS:
        for arm in ARMS:
            stem=f'{arm}_{seed}_1200'
            history=pd.read_csv(HERE/f'{stem}_curve.csv')
            assert history.step.equals(pd.Series(range(1201),name='step'))
            ix=history.criterion.idxmin()
            selected[arm,seed]=(int(history.loc[ix,'step']),history.loc[ix,'criterion'])
            d=pd.read_csv(HERE/f'{stem}_windows.csv.gz')
            for k in KEY:
                if k not in d:d[k]=None
            rows.append(d[KEY+METRICS+['ff6']].assign(arm=arm,seed=seed))
    summary=[]
    for s in SEEDS:
        for arm in ARMS:
            step,score=selected[arm,s]
            summary.append(dict(seed=s,arm=arm,selected=step,criterion=score,grouped_gain_over_none_pct=100*(-math.expm1(score-selected['none',s][1]))))
    pd.DataFrame(summary).to_csv(HERE/'repeat_source_selection.csv',index=False)
    raw=pd.concat(rows,ignore_index=True)
    keys=['role','domain','file','arm','seed']
    files=raw.groupby(keys)[METRICS].mean()
    means=files.groupby(['role','domain','arm','seed']).mean()
    means.to_csv(HERE/'repeat_domain_seed.csv')
    pairs=[]
    rng=np.random.default_rng(7488)
    for (r,d),measurements in files.reset_index().groupby(['role','domain']):
        f=measurements.groupby(['file','arm'])[METRICS].mean()
        for metric in METRICS:
            q=f[metric].unstack()
            idx=rng.integers(0,len(q),(4096,len(q)))
            for ref in ('absolute','none'):
                a,b=q.signed.to_numpy(),q[ref].to_numpy()
                lo,hi=np.quantile(100*(1-a[idx].sum(1)/b[idx].sum(1)),[.025,.975])
                pairs.append(dict(role=r,domain=d,denominator=ref,metric=metric,files=len(f.index.get_level_values('file').unique()),seeds=len(SEEDS),
                                  gain=100*(1-a.mean()/b.mean()),lo=lo,hi=hi,mean_mse=a.mean(),ref_mse=b.mean()))
    pd.DataFrame(pairs).to_csv(HERE/'repeat_paired.csv',index=False)
if __name__=='__main__':main()
