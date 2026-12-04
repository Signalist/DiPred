"""File-balanced paired evidence, bounded comparisons and full lead curves."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import *
from .metrics import PARTS,SPEC

STAGES={'full':(0,1,2,3),'cold':(0,),'second':(1,),'post':(1,2,3),'multi':(2,3),'fourth':(3,)}
MEAS=['mse','target_mean','target_var','step_mse']
EXTRA=[('Dfull','Dmean'),('constant','own'),('equivY','own'),('Yonly','equivY'),('own','publicFit'),
       ('pool','uniform'),('online_state','online_head'),('online_both','online_state'),('online_both','online_head'),
       ('map','matched'),('map','domainPublic'),('map','trainPublic'),('matched','domainPublic')]


def collect():
    units=[];leads=[];timings=[]
    for p in sorted((OUT/'scores').glob('*/*/*/*.npz')):
        m=pd.read_csv(p.with_suffix('.csv.gz'));timings.append(m)
        with np.load(p) as f:v=f['parts'];l=f['lead'];sp=f['spectrum']
        meta=m[['file','k','arm','seed','cohort']].copy()
        for bi,band in enumerate(BANDS):
            for ch in [0,1]:
                x=meta.assign(band=band,ch=ch);x[PARTS]=v[:,bi,ch]
                if bi==0:x[SPEC]=sp[:,ch]
                units.append(x)
        idx=m[['arm','cohort','file','seed']].copy()
        idx['k']=m.k
        # Average four issues first, all 200 leads remain intact.
        for arm,z in idx.groupby('arm'):
            a=l[z.index,:,:,0].mean((0,1))
            leads.append(pd.DataFrame(dict(cohort=z.cohort.iloc[0],arm=arm,seed=z.seed.iloc[0],file=z.file.iloc[0],
                                           lead=np.arange(1,201),mse=a)))
    return pd.concat(units,ignore_index=True),pd.concat(leads,ignore_index=True),pd.concat(timings,ignore_index=True)


def compare(wide,pairs,meta):
    files=wide.index;draw=np.random.default_rng(79).integers(len(files),size=(5000,len(files)))
    rows=[]
    for a,r in pairs:
        if a==r or a not in wide.columns or r not in wide.columns:continue
        x=wide[a].to_numpy();y=wide[r].to_numpy()
        assert np.isfinite(x).all() and np.isfinite(y).all()
        diff=y-x;summary=100*(1-x.mean()/y.mean())
        boots=100*(1-x[draw].mean(1)/y[draw].mean(1))
        lo,hi=np.quantile(boots,[.025,.975]) if len(x)>1 else (np.nan,np.nan)
        rows.append(dict(**meta,arm=a,ref=r,files=len(x),wins=int((diff>0).sum()),method=x.mean(),
                         reference=y.mean(),absolute=diff.mean(),gain=summary,lo=lo,hi=hi))
    return rows


def analyze():
    d,leads,time=collect();dest=OUT/'analysis';dest.mkdir(exist_ok=True)
    d.to_csv(dest/'issue-channel-band.csv.gz',index=False)
    t=time.groupby(['arm','k'])[['infer_ms','peak_issue_bytes','update_ms','updated','adaptive_bytes','trainable',
                                 'peak_update_bytes','labels_before','steps_before','steps_after']].median()
    t.to_csv(dest/'cost.csv')
    refs={'Native','C0','always','map','GF'}
    arms=sorted(set(d.arm));pairs=sorted(set(EXTRA+[(a,r) for a in arms for r in refs]))
    reg=w.read_json(OUT/'registry.json')['pairs'];tight={k for k,v in reg.items() if v['grid_exact'] and
                                            abs(v['param_delta'])<1e-8 and abs(v['log_re_ratio'])<=.15}
    results=[];summ=[]
    for (dom,band),g in d.groupby(['cohort','band']):
        for stage,ks in STAGES.items():
            x=g[g.k.isin(ks)].groupby(['file','arm'],as_index=False)[PARTS+SPEC].mean()
            summ.append(x.assign(cohort=dom,band=band,stage=stage))
            for metric in MEAS:
                w0=x.pivot(index='file',columns='arm',values=metric)
                meta=dict(cohort=dom,band=band,stage=stage,metric=metric)
                results.extend(compare(w0,pairs if metric=='mse' else [(a,'map') for a in arms]+[('Dfull','Dmean')],meta))
                if stage=='post' and band=='all' and metric=='mse':
                    w1=w0.loc[w0.index.isin(tight)]
                    if len(w1):
                        results.extend(compare(w1,[('map','matched'),('map','domainPublic'),('matched','domainPublic')],
                                               dict(meta,stage='post_tight_geometry')))
    pd.concat(summ).to_csv(dest/'trajectory.csv.gz',index=False)
    pd.DataFrame(results).to_csv(dest/'paired.csv.gz',index=False)
    curves=leads.groupby(['cohort','arm','lead'],as_index=False).mse.mean()
    curves.to_csv(dest/'lead.csv.gz',index=False)
    for dom,g in curves.groupby('cohort'):
        wide=g.pivot(index='lead',columns='arm',values='mse')
        for metric in ('mse','gain'):
            fig,ax=plt.subplots(figsize=(10,4));fig.subplots_adjust(left=.105,right=.98,bottom=.16,top=.87)
            selected=['Native','C0','map','constant','Dfull','online_state'] if metric=='mse' else ['constant','Dmean','Dfull','extraMean','pool','online_state']
            for a in selected:
                if a in wide:
                    y=wide[a] if metric=='mse' else 100*(1-wide[a]/wide['map'])
                    ax.plot(wide.index,y,lw=1.4,label=a)
            ax.set(xlim=(1,200),xlabel='Target lead (frames)',ylabel='Physical MSE' if metric=='mse' else 'MSE reduction vs map (%)',
                   title=dom.replace('_',' ')+' | four-issue stream')
            if metric=='gain':ax.axhline(0,color='black',lw=.6)
            ax.legend(fontsize=8,ncol=3);ax.grid(axis='y',alpha=.17)
            fig.savefig(dest/(dom+'-'+metric+'.png'),dpi=140);plt.close(fig)
    print('report tables',len(d),'channel-band rows',len(results),'paired estimates',flush=True)


if __name__=='__main__':analyze()
