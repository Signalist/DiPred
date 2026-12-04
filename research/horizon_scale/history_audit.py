"""Reconstruct the previous sampling coverage and the original 600-frame claim."""
import hashlib
import numpy as np
import pandas as pd
from .data import HERE,OUT,read_json,save_json


def audit():
    prior=HERE.parent/'revealed_residual/results'
    n=sum(len(f['issues']) for f in read_json(prior/'fit-cache.json')['files'])
    budget=[]
    for seed in (42,7,109):
        idx=np.random.default_rng(seed).integers(n,size=(480,4))
        for arm in ('Simple-M0','Simple-M1','SimpleWide-M1','IF-single-M1','DY-M1'):
            r=read_json(prior/str(seed)/(arm+'.json'))
            assert r['index_sha256']==hashlib.sha256(idx.tobytes()).hexdigest()
            assert r['selected']==min(r['history'],key=lambda x:x['selection'])['step']
            budget.append(dict(seed=seed,arm=arm,parameters=r['parameters'],legal=n,exposures=idx.size,
                   distinct=len(np.unique(idx)),coverage=len(np.unique(idx))/n,selected=r['selected']))
    pd.DataFrame(budget).to_csv(OUT/'old-coverage.csv',index=False)
    source=HERE.parent/'structured_residual/results/release'
    t=pd.read_csv(source/'per_trajectory.csv')
    g=t[t.arm.isin(['Native','C0'])].groupby(['segment','arm'])[['mse','checkpoint_normalized_mse']].mean().unstack()
    for metric in ('mse','checkpoint_normalized_mse'):
        g[metric,'gain']=100*(1-g[metric,'C0']/g[metric,'Native'])
    g.to_csv(OUT/'old-scale.csv')
    assert read_json(source/'provenance.json')['checkpoint_sha256']==read_json(OUT/'fit-cache.json')['native']['checkpoint_sha256']


if __name__=='__main__':audit()
