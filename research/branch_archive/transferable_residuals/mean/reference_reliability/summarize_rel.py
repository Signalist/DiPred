"""Aggregate exactly measured per-lead errors with original trajectory weighting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate_rel import pair

ROOT=Path(__file__).resolve().parent
DOMAINS=('controlled_cylinder','cylinder','fsi','foil')
DISPLAY={'native':'Native','simple':'SimpleRes','centre':'Strong direct','biv':'BIV','last':'Last observed','mean':'Observed mean',
         'trend_free_42':'Learned signed trend','anchor_patch_42':'Independent history center','phase_42':'Phase consistency','phase_blind_42':'Phase-blind control'}

def main():
    all_rows=[]
    for family in ('','trend_','anchor_','phase_','history_'):
        f=ROOT/(family+'leads.csv.gz')
        if f.exists():all_rows.append(pd.read_csv(f))
    d=pd.concat(all_rows,ignore_index=True).drop_duplicates(['domain','file','origin','arm','lead'])
    assert (d.groupby(['domain','file','origin','arm']).lead.nunique()==20).all()
    for phase in ['confirm','foil']:
        c=pd.read_csv(ROOT.parent.parent/f'{phase}_point.csv.gz');c=c.query('reference=="direct" and arm in ["native","simple","centre"]')
        c=c.rename(columns={'split':'domain'});keys=['domain','file','origin','lead']
        assert set(map(tuple,c[c.arm=='native'][keys].to_numpy()))==set(map(tuple,d[(d.domain.isin(c.domain.unique()))&(d.arm=='biv')][keys].to_numpy()))
        d=pd.concat([d,c],ignore_index=True)
    windows=d.groupby(['domain','arm','file','origin']).agg(first=('mse','first'),full=('mse','mean'),mean_field=('mean_field','mean'),dynamic=('dynamic','mean'),lag1=('lag1','mean'),lag4=('lag4','mean'),fluct_corr=('fluct_corr','mean'),fluctuation=('fluctuation','mean'))
    for c,lo,hi in [('first5',1,5),('last5',16,20)]:windows[c]=d[d.lead.between(lo,hi)].groupby(['domain','arm','file','origin']).mse.mean()
    files=windows.groupby(level=[0,1,2]).mean();s=files.groupby(level=[0,1]).mean();s.to_csv(ROOT/'summary_segments.csv')
    pairs=[]
    for dom in DOMAINS:
        tab=files.loc[dom].full
        for a in ['trend_free_42','trend_free_43','trend_free_44','anchor_patch_42','phase_42','phase_43','phase_44','phase_blind_42']:
            if a not in tab.index.get_level_values(0):continue
            for ref in ['biv','last','mean','native','simple','centre','previous','hist_clean_42','trend_hist_direct_42','phase_blind_42']:
                if ref in tab.index.get_level_values(0) and ref!=a:pairs.append(dict(domain=dom,arm=a,ref=ref,**pair(tab.loc[ref],tab.loc[a])))
    pd.DataFrame(pairs).to_csv(ROOT/'all_pairs.csv',index=False)
    lead=d[d.domain.isin(DOMAINS)].groupby(['domain','arm','file','lead']).mse.mean().groupby(level=[0,1,3]).mean().reset_index()
    ref=lead[lead.arm=='native'][['domain','lead','mse']].rename(columns={'mse':'native'})
    lead=lead.merge(ref,on=['domain','lead']);lead['correction_pct']=100*(1-lead.mse/lead.native);lead.to_csv(ROOT/'measured_curves.csv',index=False)
    for dom in DOMAINS:
        view=lead[lead.domain==dom]
        for metric,label in [('mse','Physical MSE (×10⁻⁶)'),('correction_pct','Reduction versus Native (%)')]:
            fig,ax=plt.subplots(figsize=(10,4));ax.set_title(dom.replace('_',' '));ax.set_ylabel(label);ax.set_xlabel('Forecast lead (frames)')
            for name in ['native','simple','biv','last','mean','trend_free_42','anchor_patch_42','phase_42']:
                a=view[view.arm==name].sort_values('lead')
                if len(a)==0:continue
                assert len(a)==20;ax.plot(a.lead,a[metric]*(1.e6 if metric=='mse' else 1),label=DISPLAY[name],marker='o',ms=2)
            ax.set_xticks([1,4,8,12,16,20]);ax.grid(alpha=.22);ax.legend(fontsize=7,ncol=4)
            fig.tight_layout();fig.savefig(ROOT/(dom+'_'+metric+'.png'),dpi=140);plt.close(fig)
if __name__=='__main__':main()
