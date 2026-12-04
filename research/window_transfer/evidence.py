"""Compact paired contrasts for the access, representation and decoder questions."""
import numpy as np
import pandas as pd
from .common import OUT,read_json


def parts():
    selection=read_json(OUT/'freeze.json')
    t=pd.read_csv(OUT/'curves.csv.gz')
    fit=pd.read_csv(OUT/'fits.csv')
    vals=t[t.epoch<=20].groupby(['arm','seed']).validation.min().rename('best_first20')
    f=fit.set_index(['arm','seed']).join(vals)
    f['gain_first20']=100*(1-f.best_first20/f.base_validation);f['gain_full']=100*(1-f.mse/f.base_validation)
    f[['selected','epochs','gain_first20','gain_full']].to_csv(OUT/'equal-budget.csv')
    p=pd.read_csv(OUT/'legacy-endpoint-suffix.csv.gz')
    rows=[]
    for stage,x in [('all',p),('post',p[p.start>0])]:
        for band,lo,hi in [('all',1,10),('1-20',1,1),('21-40',2,2),('41-100',3,5),('101-200',6,10)]:
            z=x[x.block.between(lo,hi)].groupby(['file','arm']).mse.mean().unstack()
            ids=np.random.default_rng(79).integers(len(z),size=(5000,len(z)))
            for a in ['B_suffix','R_suffix','prefix_token']:
                left=z.full.to_numpy();right=z[a].to_numpy()
                dist=100*(1-left[ids].mean(1)/right[ids].mean(1))
                rows.append(dict(stage=stage,band=band,reference=a,gain=100*(1-left.mean()/right.mean()),
                            lo=np.quantile(dist,.025),hi=np.quantile(dist,.975),wins=int((left<right).sum())))
    pd.DataFrame(rows).to_csv(OUT/'legacy-suffix-paired.csv',index=False)
    q=pd.read_csv(OUT/'legacy-replay.csv.gz')
    post=q[(q.suite=='online')&(q.start>0)].groupby(['lo','hi','file','arm']).mse.mean().unstack().groupby(['lo','hi']).mean()
    post['true_R_vs_zero']=100*(1-post['direct1A0']/post['direct1A0-zero'])
    post.to_csv(OUT/'legacy-post.csv')


if __name__=='__main__':parts()
