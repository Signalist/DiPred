"""Summarize trajectory-level support/query interventions and cross-protocol refresh."""
import pandas as pd
import numpy as np
from .summarize import paired
from .mechanisms import conflict
from .common import *

def contrasts(table,keys,left,right,tag,result):
    for values,part in table.groupby(keys):
        if not isinstance(values,tuple):values=(values,)
        groups=part.groupby(['domain','file','start','seed'])[[left,right]].mean().groupby(['domain','file']).mean()
        for row in paired(groups,left,right):
            result.append(dict(**dict(zip(keys,values)),contrast=tag,**row))

def run():
    b=pd.read_csv(RESULTS/'B/update-transfer.csv.gz')
    b[b.k<8].groupby(['arm','seed']).isolated_update_ms.agg(['mean','median','max','count']).to_csv(RESULTS/'B/update-cost.csv')
    rows=[]
    for l,r,tag,first,last in [('support_after','issued','support refit',0,7),
                              ('issued','without_last','latest update at next query',1,8),
                              ('issued','without_any','cumulative vs offline',0,8)]:
        valid=b[b.k.between(first,last)]
        contrasts(valid,['arm','k'],l,r,tag,rows)
        contrasts(valid.assign(k='all'),['arm','k'],l,r,tag,rows)
    pd.DataFrame(rows).to_csv(RESULTS/'B/update-summary.csv',index=False)
    a=pd.read_csv(RESULTS/'A/cancellation.csv.gz')
    save(RESULTS/'A/conflict-replication.json',{arm:[int(k) for k in conflict(frame)] for arm,frame in a.groupby('arm')})
    rows=[]
    a['horizon']=np.where(a.k==a.cut,'current','future')
    local=a.groupby(['arm','domain','file','seed','cut','horizon'])[['applied','cancelled']].mean()
    local['gain']=100*(1-local.applied/local.cancelled)
    local.gain.unstack('horizon').to_csv(RESULTS/'A/conflict-by-file.csv.gz')
    contrasts(a,['arm','cut','horizon'],'applied','cancelled','apply correction',rows)
    pd.DataFrame(rows).to_csv(RESULTS/'A/cancel-summary.csv',index=False)
    native=[]
    for task in 'AB':
        z=pd.read_csv(RESULTS/task/'trajectory-seed.csv.gz')
        native.append(z[z.arm=='native'].groupby(['domain','file']).issued.mean().rename(task))
        w=pd.read_csv(RESULTS/task/'windows.csv.gz')
        w=w.groupby(['domain','file','arm','k'])[['raw','issued','twice_dot','power']].mean()
        sums=w.groupby(['domain','arm','k']).mean()
        sums['immediate_mse_reduction']=sums.raw-sums.issued
        np.testing.assert_allclose(sums.immediate_mse_reduction,sums.twice_dot-sums.power,rtol=1e-8,atol=1e-15)
        sums.to_csv(RESULTS/task/'direction.csv')
        lock=load(HERE/'protocol/deploy.json')[task];ref=lock['reference']
        seeds=[]
        for seed,part in z.groupby('seed'):
            avg=part.groupby(['domain','arm']).issued.mean().unstack('arm').loc[list(DOMAINS)]
            ratio=avg.div(avg[ref],axis=0)
            for n in ratio:seeds.append(dict(seed=seed,arm=n,J=ratio[n].mean(),worst=ratio[n].max()))
        pd.DataFrame(seeds).to_csv(RESULTS/task/'seeds.csv',index=False)
    pd.DataFrame(paired(pd.concat(native,axis=1),'B','A')).to_csv(RESULTS/'native-refresh.csv',index=False)

if __name__=='__main__':run()

