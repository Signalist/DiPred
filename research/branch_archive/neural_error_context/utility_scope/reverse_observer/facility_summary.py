"""Report pre-registered files alongside overlap sensitivity and condition-cluster intervals."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from summarize_panel import METRICS
HERE=Path(__file__).resolve().parent
DISPLAY={'native':'DiPred','simple_refit':'SimpleRes','fforma6':'History FFORMA','mix_expanded_logit':'Local convex combination','spatial_none_42_1200':'Spatial, no error image','spatial_signed_42_1200':'Spatial, signed image'}
CANDIDATES=['obs_expanded_signed_42_1200','spatial_signed_42_1200','spatial_signed_42_2400','spatial_signed_7_1200','spatial_signed_109_1200','phase_time_42_900']
def main(role):
    df=pd.read_csv(HERE/f'{role}_point.csv.gz')
    law=pd.read_csv(HERE/f'{role}_probability.csv.gz')
    if df.empty:
        manifest=json.loads((HERE.parent/'cohorts/ntnu'/f'{role}_cache.json').read_text())
        assert all(not r['eligible_origins'] for r in manifest['records'])
        print(role,'no eligible windows',len(manifest['records']),'registered files')
        return
    assert not df.duplicated(['file','origin','arm','lead']).any()
    assert df.groupby(['file','origin','arm']).lead.nunique().eq(20).all()
    assert law.groupby(['file','origin','arm'])['query'].nunique().eq(6).all()
    assert df[METRICS].notna().all().all()
    audit=pd.read_csv(HERE/'facility_overlap_files.csv')
    keep=set(audit[(audit.role==role)&audit.content_screened].file)
    cols=['file','arm']
    curves=[];flat=[];paired=[];by_condition=[];queries=[];files_all=[]
    for name,g in [('registered',df),('content_screened',df[df.file.isin(keep)])]:
        if g.empty:continue
        files=g.groupby(cols)[METRICS].mean()
        for k,mask in [('first',g.lead==1),('first5',g.lead<=5),('last5',g.lead>=16)]:
            files[k]=g[mask].groupby(cols).mse.mean()
        groups=g[['file','group']].drop_duplicates().set_index('file')['group']
        f=files.reset_index()
        f['group']=f.file.map(groups)
        files_all.append(f.assign(scope=name))
        stats=files.groupby('arm').mean()
        stats['files']=len(groups)
        stats['windows']=len(g[['file','origin']].drop_duplicates())
        flat.append(stats.reset_index().assign(scope=name))
        by_condition.append(g.groupby(['group','origin','file','arm'])[METRICS].mean().groupby(['group','origin','arm']).mean().reset_index().assign(scope=name))
        curves.append(g.groupby(['file','arm','lead']).mse.mean().groupby(['arm','lead']).mean().reset_index().assign(scope=name))
        tab=f.pivot(index='file',columns='arm',values='mse')
        # Resample clusters, preserving the file-weighted estimator if they have unequal counts.
        clusters=groups.loc[tab.index] if role=='ntnu' else pd.Series(tab.index,index=tab.index)
        sums=tab.groupby(clusters).sum()
        n=len(sums)
        ix=np.random.default_rng(1943).integers(0,n,(4096,n))
        for c in CANDIDATES:
            for ref in tab:
                ratio=100*(1-tab[c].mean()/tab[ref].mean())
                reps=100*(1-sums[c].to_numpy()[ix].sum(1)/sums[ref].to_numpy()[ix].sum(1))
                lo,hi=np.quantile(reps,[.025,.975]) if n>1 else (np.nan,np.nan)
                paired.append(dict(scope=name,candidate=c,reference=ref,files=len(tab),clusters=n,file_wins=int((tab[c]<tab[ref]).sum()),gain=ratio,lo=lo,hi=hi))
        ll=law[law.file.isin(set(groups.index))]
        queries.append(ll.groupby(['file','arm','query'])[['crps','normalized_crps','pin95','cov90','width90']].mean().groupby(['arm','query']).mean().reset_index().assign(scope=name))
    for tag,data in [('absolute',flat),('file',files_all),('curves',curves),('conditions',by_condition),('probability_summary',queries)]:
        pd.concat(data).to_csv(HERE/f'{role}_{tag}.csv',index=False)
    pd.DataFrame(paired).to_csv(HERE/f'{role}_paired.csv',index=False)
    tab=curves[0].pivot(index='lead',columns='arm',values='mse').sort_index()
    assert list(tab.index)==list(range(1,21))
    for tag in ('mse','native_gain'):
        fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
        vals=tab if tag=='mse' else 100*(1-tab.div(tab.native,axis=0))
        for k,l in DISPLAY.items(): ax.plot(vals.index,vals[k],label=l,lw=1.7,marker='o',ms=2.5)
        ax.set(xlabel='Forecast lead (frames)',ylabel='Physical velocity MSE' if tag=='mse' else 'MSE reduction relative to DiPred (%)',xlim=(.8,20.2),xticks=[1,4,8,12,16,20])
        ax.grid(axis='y',alpha=.22);ax.legend(frameon=False,fontsize=8,ncol=3)
        fig.savefig(HERE/f'{role}_{tag}.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('role',choices=['ntnu','meshgraphnets']);main(p.parse_args().role)
