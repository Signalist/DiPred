"""Aggregate physical files, preserving the registered and frame-overlap sensitivities."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
METRICS=['mse','mean_field','dynamic','lag1','lag4','energy','dot','fluctuation','target_fluctuation','fluct_corr']
DISPLAY={'native':'DiPred','simple_refit':'SimpleRes (refit)','empirical':'Inverse error','increment_ar':'Increment AR',
         'matched_affine_1200':'Matched affine','field_42':'Signed field'}
def aggregate(df,keys,met):
    return df.groupby([*keys,'file','arm'])[met].mean().groupby([*keys,'arm']).mean()

def run(phase):
    points=pd.read_csv(ROOT/f'{phase}_point.csv.gz')
    laws=pd.read_csv(ROOT/f'{phase}_probability.csv.gz')
    overlaps=pd.read_csv(ROOT/'cohorts/well_cross_file.csv')
    excluded=set()
    if phase.startswith('well_'):
        matches=overlaps[(overlaps[['projected_equal','raw_equal']].max(axis=1)>=5)&(overlaps.phase==phase[5:])]
        excluded=set(matches.file)
    points['phase']=phase;laws['phase']=phase
    assert points[METRICS].notna().all().all()
    assert points.groupby(['file','origin','arm']).lead.apply(lambda s:sorted(s)==list(range(1,21))).all()
    assert laws.groupby(['file','origin','arm'])['query'].nunique().eq(6).all()
    primary='fixed_signed_42' if phase=='convection' else 'field_42'
    display=DISPLAY if phase!='convection' else {'native':'DiPred','fforma6':'FFORMA (6)','empirical':'Inverse error','fixed_history_42':'History refit','matched_affine_1200':'Matched affine','fixed_signed_42':'Frozen center + signed update'}
    if phase=='convection':
        # The source lineage receipt records overlap independently of any score.
        import json
        receipt=json.loads((ROOT/'cohorts/rayleigh/content.json').read_text())
        if receipt['unique_after_rule']!=receipt['originals_registered']:raise ValueError('Use reviewed convection alias list before scoring sensitivity')
    whole=[];ratios=[];regimes=[];probs=[];curves=[]
    for scope in ('registered','content_screened'):
        df=points if scope=='registered' else points[~points.file.isin(excluded)]
        prob=laws if scope=='registered' else laws[~laws.file.isin(excluded)]
        f=df.groupby(['file','arm'])[METRICS].mean()
        core=f.groupby('arm').mean()
        for lab,mask in [('first',df.lead==1),('first5',df.lead<=5),('last5',df.lead>=16)]:
            core[lab]=df[mask].groupby(['file','arm']).mse.mean().groupby('arm').mean()
        core['files']=df.file.nunique()
        core['windows']=df[['file','origin']].drop_duplicates().shape[0]
        whole.append(core.reset_index().assign(scope=scope))
        tab=f.mse.unstack()
        a=tab[primary]
        for k in tab:
            ref=tab[k];d=dict(percent=100*(1-a.mean()/ref.mean()),wins=int((a<ref).sum()),files=len(ref))
            # Descriptive paired file resampling. Re condition is not independently resampled.
            if len(ref)>1:
                idx=np.random.default_rng(32056).integers(0,len(ref),(4000,len(ref)))
                qq=100*(1-a.to_numpy()[idx].mean(1)/ref.to_numpy()[idx].mean(1))
                d['lo'],d['hi']=np.quantile(qq,[.025,.975])
            ratios.append(dict(scope=scope,reference=k,**d))
        reg=aggregate(df,['group','origin'],METRICS).reset_index().assign(scope=scope)
        regimes.append(reg)
        curves.append(aggregate(df,['lead'],['mse']).reset_index().assign(scope=scope))
        probs.append(aggregate(prob,['query'],['crps','normalized_crps','pin95','cov90','width90']).reset_index().assign(scope=scope))
    for suffix,parts in [('absolute',whole),('conditions',regimes),('query_scores',probs),('curves',curves)]:
        pd.concat(parts).to_csv(ROOT/f'{phase}_{suffix}.csv',index=False)
    pd.DataFrame(ratios).to_csv(ROOT/f'{phase}_paired.csv',index=False)
    cs=curves[-1].pivot(index='lead',columns='arm',values='mse')
    for what in ('mse','native_gain'):
        fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
        z=cs if what=='mse' else 100*(1-cs.div(cs.native,axis=0))
        for k,title in display.items():
            ax.plot(z.index,z[k],label=title,marker='o',ms=2.6,lw=1.7)
        ax.set(xlabel='Forecast lead (frames)',ylabel=('Physical velocity MSE' if what=='mse' else 'MSE reduction vs DiPred (%)'),xticks=[1,4,8,12,16,20],xlim=(.8,20.2))
        ax.grid(axis='y',alpha=.2);ax.legend(ncol=3,frameon=False,fontsize=8)
        fig.savefig(ROOT/f'{phase}_{what}.png',dpi=150)
        plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phases',nargs='+')
    for phase in p.parse_args().phases:run(phase)
