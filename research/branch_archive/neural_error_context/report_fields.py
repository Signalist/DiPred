"""Build file-equal, within-file cadence and regime tables and true 20-lead figures."""
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def contrast(a,b):
    av=a.to_numpy();bv=b.to_numpy()
    rng=np.random.default_rng(32056);ix=rng.integers(0,len(av),(4000,len(av)))
    val=100*(1-av.mean()/bv.mean())
    boots=100*(1-av[ix].mean(1)/bv[ix].mean(1))
    return dict(files=len(av),candidate_mse=av.mean(),baseline_mse=bv.mean(),percent=val,lo=np.quantile(boots,.025),hi=np.quantile(boots,.975),wins=int((av<bv).sum()))

def run(role,config):
    cfg=json.loads((ROOT/config).read_text());main=cfg['primary'];cands=cfg['candidates'];refs=cfg['report_baselines']
    raw=pd.read_csv(ROOT/f'unified_{role}_point.csv.gz')
    wf=ROOT/f'unified_{role}_wide.csv.gz'
    if wf.exists():raw=pd.concat([raw,pd.read_csv(wf)],ignore_index=True)
    lid=ROOT/f'{role}_lineage.json'
    if lid.exists():
        lin=pd.DataFrame(json.loads(lid.read_text())['files'])[['domain','file','unique']]
        raw=raw.merge(lin,on=['domain','file'],validate='many_to_one');assert raw.unique.notna().all()
    else:raw['unique']=True
    # Absolute file means at the declared domain are always shown; each raw lead exists, in order, for each prediction.
    assert (raw.groupby(['domain','file','rate','origin','arm']).lead.nunique()==20).all()
    met=['mse','mean_field','dynamic','lag1','lag4','dot','energy','fluctuation','fluct_corr']
    tab=[];pairs=[];strata=[];curves=[]
    for mode,df in [('registered',raw),('unique',raw[raw.unique])]:
        if not len(df):continue
        f=df.groupby(['domain','file','arm'])[met].mean().reset_index()
        absolute=f.groupby(['domain','arm'])[met].mean().reset_index().assign(scope=mode)
        tab.append(absolute)
        for (dom,rate),d0 in df.groupby(['domain','rate']):
            for seg,d in [('all',d0),('first',d0[d0.lead==1]),('first5',d0[d0.lead<=5]),('last5',d0[d0.lead>=16])]:
                for metric in (['mse','dynamic','lag1','lag4'] if seg=='all' else ['mse']):
                    d1=d.groupby(['file','arm'])[metric].mean().unstack()
                    for arm in [main,*cfg.get('secondary',[])]:
                        for ref in refs:
                            if ref!=arm and ref in d1 and arm in d1:
                                pairs.append(dict(scope=mode,domain=dom,rate=rate,segment=seg,metric=metric,arm=arm,reference=ref,**contrast(d1[arm],d1[ref])))
            # Oracle buckets explicitly marked; do not route test predictions using these labels.
            for useful,dd in d0.groupby(d0.backbone_gap_oracle<0):
                d1=dd.groupby(['file','arm']).mse.mean().unstack()
                for ref in refs:
                    if ref in d1 and ref!=main:strata.append(dict(scope=mode,domain=dom,rate=rate,oracle_q_beats_s=useful,windows=dd[dd.arm==main].shape[0]//20,reference=ref,**contrast(d1[main],d1[ref])))
        cr=df.groupby(['domain','file','arm','lead']).mse.mean().groupby(['domain','arm','lead']).mean().rename('mse').reset_index()
        curves.append(cr.assign(scope=mode))
    pd.concat(tab).to_csv(ROOT/f'{role}_absolute.csv',index=False)
    pd.DataFrame(pairs).to_csv(ROOT/f'{role}_contrasts.csv',index=False)
    pd.DataFrame(strata).to_csv(ROOT/f'{role}_oracle_strata.csv',index=False)
    cs=pd.concat(curves);cs.to_csv(ROOT/f'{role}_curves.csv',index=False)
    for dom,df in cs[cs.scope=='unique'].groupby('domain'):
        p=df.pivot(index='lead',columns='arm',values='mse')
        plot=[a for a in ['native','simple_refit','strong','spectral_history','weighted12_42',main] if a in p]
        for name in ('mse','native_gain'):
            fig,ax=plt.subplots(figsize=(10,4));xx=p if name=='mse' else (1-p.div(p.native,axis=0))*100
            for arm in plot:ax.plot(xx.index,xx[arm],marker='.',label=arm)
            if name=='mse':ax.set_yscale('log')
            ax.set(xlim=(1,20),xticks=[1,4,8,12,16,20],xlabel='Forecast frame',ylabel='Physical MSE' if name=='mse' else 'MSE reduction vs Native (%)',title=dom.replace('_',' '))
            ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=3);fig.tight_layout()
            fig.savefig(ROOT/f'{role}_{dom}_{name}.png',dpi=160);plt.close(fig)
    law=ROOT/f'unified_{role}_law.csv.gz'
    if law.exists():
        y=pd.read_csv(law)
        y.groupby(['domain','file','arm','query'])[['crps','normalized_crps','pin95','cov90','width90']].mean().groupby(['domain','arm','query']).mean().to_csv(ROOT/f'{role}_probability.csv')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role');p.add_argument('config');a=p.parse_args();run(a.role,a.config)
