"""Trajectory-paired uncertainty, physical archive tables, costs and complete curves."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *

def paired(files,left,right):
    result=[];ratios=[];boots=[];rng=np.random.default_rng(18009)
    for d,rows in files.groupby(level='domain'):
        m=rows[[left,right]].to_numpy()
        draws=m[rng.integers(len(m),size=(5000,len(m)))].mean(1)
        sampled=draws[:,0]/draws[:,1];ratio=m[:,0].mean()/m[:,1].mean()
        lo,hi=np.quantile(100*(1-sampled),[.025,.975])
        result.append(dict(domain=d,J=ratio,gain=100*(1-ratio),low=lo,high=hi,wins=int((m[:,0]<m[:,1]).sum()),files=len(m)))
        if d in DOMAINS:ratios.append(ratio);boots.append(sampled)
    lo,hi=np.quantile(100*(1-np.mean(boots,0)),[.025,.975])
    result.append(dict(domain='primary',J=np.mean(ratios),gain=100*(1-np.mean(ratios)),low=lo,high=hi,worst=max(ratios)))
    return result

def parent_cost(task,spec,seed):
    n=spec['arm']
    mapping={'B3-spatial-online':'B3-spatial-online','simple_online':'simple'}
    n=mapping.get(n,n)
    for f in [PARENT/'results'/p/task/n/str(seed)/'fit.json' for p in ('fits','attempts')]:
        if f.exists():
            a=load(f);return dict(offline_seconds=a.get('seconds',0),exposures=a.get('block_exposures',0),
                                  fit_native=a.get('training_and_selection_native_calls',0),fit_mib=None,origin='parent')

def fit_cost(task,name,row,seed):
    spec=row['spec'];family=spec['family']
    if family=='parent':return parent_cost(task,spec,seed)
    if family=='extended':
        a=load(RESULTS/'baseline'/task/spec['kind']/str(seed)/'fit.json')
        return dict(offline_seconds=a['seconds'],exposures=a['train_blocks'],fit_native=a['bank_native_calls'],fit_mib=a['peak_mib'],origin='extended; 36 prior epochs')
    if family=='online':
        pp=fit_cost('B','patch72',dict(spec=dict(family='extended',kind='patch')),seed)
        ca=load(RESULTS/'baseline/B/calibrated'/str(seed)/'fit.json')
        pp.update(offline_seconds=pp['offline_seconds']+ca['seconds'],exposures=pp['exposures']+ca['blocks'],
                  fit_native=pp['fit_native']+ca['train_inner_native_calls'],fit_mib=max(pp['fit_mib'],ca['peak_mib']),origin='patch + shared projection')
        if spec.get('kind')=='meta':
            a=load(RESULTS/'trials'/task/name/str(seed)/'fit.json')
            pp.update(offline_seconds=pp['offline_seconds']+a['seconds'],exposures=pp['exposures']+a['query_blocks'],
                      fit_mib=max(pp['fit_mib'],a['peak_mib']),origin='patch + projection + meta')
        return pp
    a=load(RESULTS/'trials'/task/name/str(seed)/'fit.json')
    return dict(offline_seconds=a['seconds'],exposures=a['counts']['exposures'],fit_native=a['batch_native_calls'],
                fit_mib=a['peak_mib'],origin='increment from parent A3; actual batched calls')

def draw(task,lock,curves,axis,dest):
    chosen=['native',lock['reference'],lock['examined']]
    candidates=['anchor72','closed_stop2'] if task=='A' else ['patch','readout_cum','support_group']
    chosen=list(dict.fromkeys(chosen+[a for a in candidates if a in lock['arms']]))
    wide=curves[curves.domain.isin(DOMAINS)].pivot(index=['domain',axis],columns='arm',values='issued')
    for ref in [None,'native',lock['reference']]:
        tab=wide[chosen] if ref is None else 100*(1-wide[chosen].div(wide[ref],axis=0))
        series=tab.groupby(axis).mean()
        fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
        for n in chosen:ax.plot(series.index,series[n],label=n,lw=1.5)
        ax.set_xlim(1,series.index.max())
        ax.set_xticks(([1]+list(range(20,181,20))) if axis=='position' else [1,5,10,15,20])
        ax.set_xlabel('Lead from initial H20' if task=='A' else ('Online position' if axis=='position' else 'Local lead from refreshed H20'))
        ax.set_ylabel('Physical MSE' if ref is None else 'Reduction vs '+ref+' (%)')
        ax.grid(axis='y',alpha=.2)
        ax.legend(ncol=3,fontsize=8,frameon=False,loc='lower center',bbox_to_anchor=(.5,1))
        fig.savefig(dest/(axis+'-'+('mse' if ref is None else 'vs-'+ref)+'.png'),dpi=120);plt.close(fig)

def analyze(task):
    lock=load(HERE/'protocol/deploy.json')[task];dest=RESULTS/task;dest.mkdir(parents=True,exist_ok=True)
    parts=[];receipts=[];costs=[]
    cols=['domain','file','start','arm','seed']
    metric=['raw','issued','twice_dot','power']
    for name,row in lock['arms'].items():
        for seed in SEEDS:
            f=CACHE/'outer'/task/name/str(seed);rc=pd.read_csv(f/'receipts.csv.gz');receipts.append(rc)
            actual=np.load(f/'leads.npz')['metrics']
            ids=rc[cols+['k']].loc[rc.index.repeat(40)].reset_index(drop=True)
            ids['channel']=np.tile(np.repeat(['u','v'],20),len(rc));ids['lead']=np.tile(np.arange(1,21),2*len(rc))
            ids['position']=20*ids.k+ids.lead;ids[metric]=actual.reshape(-1,4);parts.append(ids)
            score=load(f/'score.json');c=score['cost']
            family=row['spec']['family']
            parent=None
            if family in ('closed','separate'):parent='A3-closed'
            if family=='online':parent='patch'
            if family=='extended':
                parent='simple_open' if task=='A' else row['spec']['kind']
            inherited=parent_cost(task,dict(arm=parent),seed) if parent else None
            costs.append(dict(arm=name,seed=seed,lineage_parent=parent,
                              inherited_seconds=inherited['offline_seconds'] if inherited else 0.,
                              inherited_exposures=inherited['exposures'] if inherited else 0,
                              inherited_native=inherited['fit_native'] if inherited else 0,
                              issue_ms=1000*c['predict_seconds']/c['backbone_calls'],
                              reveal_ms=1000*c['reveal_seconds']/c['backbone_calls'],peak_mib=score['peak_mib'],
                              **c,**fit_cost(task,name,row,seed)))
    x=pd.concat(parts,ignore_index=True);x.to_csv(dest/'frame-channel.csv.gz',index=False)
    pd.concat(receipts,ignore_index=True).to_csv(dest/'receipts.csv.gz',index=False);pd.DataFrame(costs).to_csv(dest/'costs.csv',index=False)
    x.groupby(cols+['k','channel'])[metric].mean().to_csv(dest/'windows.csv.gz')
    t=x.groupby(cols)[metric].mean().groupby(['domain','file','arm','seed']).mean()
    t.to_csv(dest/'trajectory-seed.csv.gz')
    files=t.groupby(['domain','file','arm']).mean()
    per_domain=files.groupby(['domain','arm']).mean()
    per_domain.to_csv(dest/'domains.csv');wide=files.issued.unstack('arm')
    rows=[];risk=[]
    for n in lock['arms']:
        for ref in dict.fromkeys(['native',lock['reference'],'A2-spectral' if task=='A' else 'patch',
                 'anchor72' if task=='A' else 'simple72_adam']):
            rows.extend([dict(arm=n,reference=ref,**r) for r in paired(wide,n,ref)])
        for (d,file),r in wide.iterrows():
            risk.append(dict(arm=n,domain=d,file=file,mse=r[n],ratio=r[n]/r[lock['reference']]))
    pairs=[('closed_stop2','closed_native'),('closed_grad2','closed_stop2'),('closed_grad3','closed_stop3')] if task=='A' else [(n,r) for n in lock['arms'] if n.startswith(('next','support')) for r in ['readout_frozen','readout_cum','support_group']]
    for n,ref in pairs:
        if n in wide and ref in wide and n!=ref:
            rows.extend([dict(arm=n,reference=ref,**v) for v in paired(wide,n,ref)])
    pd.DataFrame(rows).drop_duplicates(['arm','reference','domain']).to_csv(dest/'paired.csv',index=False)
    pd.DataFrame(risk).to_csv(dest/'files.csv',index=False)
    segments=[]
    for name,lo,hi in [('cold',1,20),('early',1,60),('middle',61,120),('late',121,180),('tail',161,180)]:
        v=x[x.position.between(lo,hi)].groupby(cols).issued.mean().groupby(['domain','file','arm']).mean().groupby(['domain','arm']).mean()
        segments.append(v.rename('mse').reset_index().assign(segment=name))
    pd.concat(segments).to_csv(dest/'segments.csv',index=False)
    for axis in (['position'] if task=='A' else ['position','lead']):
        curve=x.groupby(cols+[axis]).issued.mean().groupby(['domain','file','arm',axis]).mean().groupby(['domain','arm',axis]).mean().reset_index()
        curve.to_csv(dest/(axis+'.csv'),index=False);draw(task,lock,curve,axis,dest)

if __name__=='__main__':analyze(sys.argv[1])
