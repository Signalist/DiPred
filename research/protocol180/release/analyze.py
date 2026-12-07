"""Trajectory-weighted physical outcomes, paired intervals and timing for each protocol."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ..paths import *
from ..train import DOMAINS,SEEDS

def analyze(task):
    lock=load(HERE/'results/outer-lock.json')[task];dest=HERE/'results'/task
    dest.mkdir(parents=True,exist_ok=True)
    parts=[];receipts=[];costs=[]
    for arm in lock['arms']:
        for seed in SEEDS:
            p=CACHE/'outer'/task/arm/str(seed);r=pd.read_csv(p/'receipts.csv.gz')
            receipts.append(r);costs.append(dict(arm=arm,seed=seed,**load(p/'cost.json')))
            a=np.load(p/'leads.npz')['metrics']
            ids=r[['domain','file','start','k','arm','seed']].loc[r.index.repeat(40)].reset_index(drop=True)
            ids['channel']=np.tile(np.repeat(['u','v'],20),len(r))
            ids['local_lead']=np.tile(np.arange(1,21),2*len(r))
            ids['position']=20*ids.k+ids.local_lead
            ids[['instant_base','issued','twice_dot','power']]=a.reshape(-1,4)
            parts.append(ids)
    x=pd.concat(parts,ignore_index=True)
    cols=['domain','file','start','arm','seed']
    x.to_csv(dest/'frame-channel.csv.gz',index=False)
    pd.concat(receipts).to_csv(dest/'receipts.csv.gz',index=False);pd.DataFrame(costs).to_csv(dest/'cost.csv',index=False)
    numeric=['instant_base','issued','twice_dot','power']
    x.groupby(cols+['k','channel'])[numeric].mean().to_csv(dest/'window-channel.csv.gz')
    x.groupby(cols)[numeric].mean().to_csv(dest/'episode.csv.gz')
    tr=x.groupby(cols)[numeric].mean().groupby(['domain','file','arm','seed']).mean()
    tr.to_csv(dest/'trajectory-seed.csv.gz')
    per=tr.groupby(['domain','file','arm']).mean()
    d=per.groupby(['domain','arm']).mean().reset_index()
    for name,col in [('native','native'),(lock['reference'],'reference'),(lock['simple'],'simple')]:
        base=d[d.arm==name].set_index('domain').issued
        d['gain_'+col]=100*(1-d.issued/d.domain.map(base))
    base=d[d.arm=='native'].set_index('domain').issued
    d['inherited_pp']=100*(1-d.instant_base/d.domain.map(base))
    d['instant_pp']=100*(d.instant_base-d.issued)/d.domain.map(base)
    np.testing.assert_allclose(d.gain_native,d.inherited_pp+d.instant_pp,atol=1e-10)
    d.to_csv(dest/'domain.csv',index=False)
    y=per.issued.unstack('arm')
    rng=np.random.default_rng(180);cis=[]
    for name in lock['arms']:
        boots=[];ratios=[]
        for dom,f in y.groupby(level='domain'):
            m=f[[name,lock['reference']]].to_numpy()
            u,v=m[rng.integers(len(m),size=(5000,len(m)))].mean(1).T
            ratio=m[:,0].mean()/m[:,1].mean()
            if dom in DOMAINS:boots.append(u/v);ratios.append(ratio)
            q=np.quantile(100*(1-u/v),[.025,.975])
            cis.append(dict(arm=name,domain=dom,J=ratio,gain=100*(1-ratio),low=q[0],high=q[1],wins=int((m[:,0]<m[:,1]).sum()),files=len(m)))
        q=np.quantile(100*(1-np.mean(boots,axis=0)),[.025,.975])
        cis.append(dict(arm=name,domain='primary',J=np.mean(ratios),gain=100*(1-np.mean(ratios)),low=q[0],high=q[1],
                        worst=max(ratios)))
    pd.DataFrame(cis).to_csv(dest/'paired.csv',index=False)
    segments=[]
    for label,low,high in [('early',1,60),('middle',61,120),('late',121,180),('last20',161,180),('cold',1,20),('post',21,180)]:
        t=x[x.position.between(low,high)].groupby(cols).issued.mean().groupby(['domain','file','arm']).mean().groupby(['domain','arm']).mean()
        segments.append(t.rename('mse').reset_index().assign(segment=label))
    pd.concat(segments).to_csv(dest/'segments.csv',index=False)
    show=list(dict.fromkeys(['native',lock['simple'],lock['reference'],lock['examined']]))
    for axis in (['position'] if task=='A' else ['position','local_lead']):
        t=x.groupby(cols+[axis]).issued.mean().groupby(['arm','domain','file',axis]).mean().groupby(['arm','domain',axis]).mean()
        t.to_csv(dest/(axis+'.csv'))
        wide=t.unstack('arm');main=wide.loc[wide.index.get_level_values('domain').isin(DOMAINS)]
        for tag in ('mse','gain'):
            frame=main[show] if tag=='mse' else 100*(1-main[show].div(main.native,axis=0))
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            frame.groupby(axis).mean().plot(ax=ax,lw=1.4)
            ax.set_xlabel('Lead from initial observation' if task=='A' else ('Online issue position' if axis=='position' else 'Lead within refreshed block'))
            ax.set_ylabel('Physical MSE' if tag=='mse' else 'MSE reduction vs native (%)')
            ax.set_title(task+' / three domains, equal trajectory weights');fig.savefig(dest/(axis+'-'+tag+'.png'),dpi=120);plt.close(fig)
if __name__=='__main__':
    import sys
    analyze(sys.argv[1])
