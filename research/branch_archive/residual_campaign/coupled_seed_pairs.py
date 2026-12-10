"""Average seeds within physical files before original-file paired bootstrap."""
import numpy as np
import pandas as pd
from coupled_model import ROOT


def make():
    d=pd.read_csv(ROOT/'coupled_files.csv.gz')
    methods=['pixelscore','haarscore']
    multi=[]
    for m in methods:
        for seed in (42,43,44):
            part=d[d.method==f'{m}_{seed}'].copy()
            if not len(part):raise ValueError(f'missing seed {seed} of {m}')
            multi.append(part.assign(seed=seed,arm=m))
    t=pd.concat(multi)
    assert t.groupby(['split','file','arm','subset']).seed.nunique().min()==3
    f=t.groupby(['split','file','arm','subset']).normalized_crps.mean().reset_index().rename(columns={'arm':'method'})
    d=pd.concat((d,f),ignore_index=True)
    out=[]
    for (sp,sub),rows in d.groupby(['split','subset']):
        w=rows.pivot(index='file',columns='method',values='normalized_crps')
        ids=np.random.default_rng(230108).integers(len(w),size=(10000,len(w)))
        for m in methods:
            for ref in ['separable','joint','mixed_42','correlated','scalar32','scalar_empirical','haarscore','pixelscore']:
                if ref==m:continue
                a,b=w[m].to_numpy(),w[ref].to_numpy()
                delta=100*(1-a[ids].mean(1)/b[ids].mean(1))
                out.append(dict(split=sp,subset=sub,method=m,ref=ref,files=len(w),wins=sum(a<b),
                   score=a.mean(),reference=b.mean(),gain=100*(1-a.mean()/b.mean()),lo=np.quantile(delta,.025),hi=np.quantile(delta,.975)))
    pd.DataFrame(out).to_csv(ROOT/'coupled_multiseed_pairs.csv',index=False)


if __name__=='__main__':make()
