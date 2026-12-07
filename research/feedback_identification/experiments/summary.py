"""Trajectory-resampled intervals for the frozen deployment rule and decomposition of net gain."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
out=Path('research/feedback_identification/experiments/outer')
w=pd.read_csv(out/'window-channel.csv.gz')
a=pd.read_csv(out/'projection.csv.gz')
c=pd.read_csv(out/'confidence.csv.gz')
rows=[]
rng=np.random.default_rng(37)
for stage,t in w.groupby('stage'):
    per=t.groupby(['domain','name','method']).mse.mean().unstack()
    seeds=t.groupby(['domain','seed','name','method']).mse.mean().groupby(['domain','seed','method']).mean().unstack()
    for panel in ['core','stress-inclusive']:
        g=per.drop(index='airfoil',errors='ignore') if panel=='core' else per
        boot=[];ratios=[]
        for _,d in g.groupby(level='domain'):
            z=d[['reliability','prior']].to_numpy()
            i=rng.integers(len(z),size=(5000,len(z)))
            m=z[i].mean(1)
            boot.append(m[:,0]/m[:,1]);ratios.append(z[:,0].mean()/z[:,1].mean())
        s=seeds.drop(index='airfoil',errors='ignore') if panel=='core' else seeds
        seed_j=(s.reliability/s.prior).groupby('seed').mean()
        interval=np.quantile(100*(1-np.mean(boot,axis=0)),[.025,.975])
        rows.append(dict(stage=stage,panel=panel,J=np.mean(ratios),gain=100*(1-np.mean(ratios)),
                         low=interval[0],high=interval[1],seeds=seed_j.to_dict()))
pd.DataFrame(rows).to_csv(out/'primary.csv',index=False)
g=a[a.method=='reliability'].groupby(['stage','domain','file']).mean(numeric_only=True).groupby(['stage','domain']).mean()
base=w[w.method=='prior'].groupby(['stage','domain','name']).mse.mean().groupby(['stage','domain']).mean()
for col in ['mean_gain','amplitude_gain','orthogonal_gain','total_gain']:
    g[col+'_pp']=100*g[col]/base
g.to_csv(out/'attribution.csv')
c['open']=c.skill>0
c['positive_next']=c.next_motion_gain>0
c.groupby(['stage','domain','file']).mean(numeric_only=True).groupby(['stage','domain']).mean().to_csv(out/'support-transfer.csv')
