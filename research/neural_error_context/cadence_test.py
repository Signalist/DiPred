"""Within-file cadence shifts and pre-issue activity strata, with source-only cutpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from report_fields import contrast
ROOT=Path(__file__).resolve().parent

def fit_cutpoints():
    frames=[]
    for role in ('source_selection','sim_validation'):
        r=pd.read_csv(ROOT/f'unified_{role}_point.csv.gz',usecols=['arm','lead','observed_activity','observed_variance','file','domain','origin','rate'])
        r=r[(r.arm=='spectral_history')&(r.lead==1)].copy()
        r['ratio']=r.observed_activity/r.observed_variance.clip(lower=1e-15)
        frames.append(r)
    # These cuts are diagnostic nuisance strata fixed without external targets.
    d=pd.concat(frames);q=d.ratio.quantile([1/3,2/3]).tolist()
    (ROOT/'activity_lock.json').write_text(json.dumps(dict(cutpoints=q,observable='Mean adjacent squared history increment divided by within-prefix temporal variance; pooled source windows',roles=['source_selection','sim_validation']),indent=2)+'\n')

def compare(role,plan):
    cfg=json.loads((ROOT/plan).read_text());name=cfg['primary']
    d=pd.read_csv(ROOT/f'unified_{role}_point.csv.gz')
    cuts=json.loads((ROOT/'activity_lock.json').read_text())['cutpoints']
    ms=d.groupby(['domain','file','rate','origin','arm'],as_index=False).agg(mse=('mse','mean'),activity=('observed_activity','first'),variance=('observed_variance','first'),qgap=('backbone_gap_oracle','first'))
    d=ms.pivot(index=['domain','file','rate','origin'],columns='arm',values='mse').reset_index()
    meta=ms[ms.arm==name].copy();meta['activity_band']=np.digitize(meta.activity/meta.variance.clip(lower=1e-15),cuts)
    d=d.merge(meta[['domain','file','rate','origin','activity_band','qgap']],on=['domain','file','rate','origin'],validate='one_to_one')
    ledger=ROOT/f'{role}_lineage.json';features=['domain','file']
    lin=pd.DataFrame(json.loads(ledger.read_text())['files'])[features+['unique']]
    d=d.merge(lin,on=features,validate='many_to_one')
    if not d['unique'].notna().all():raise RuntimeError('missing lineage')
    out=[];conditional=[]
    for scope,t in [('registered',d),('unique',d[d.unique])]:
        for (dom,level),g in t.groupby(['domain','activity_band']):
            for ref in ['BIV','spectral_history','exact12_42','neural/mixed/xonly/42','neural/mixed/raw/42']:
                vv=g.groupby('file')[[name,ref]].mean()
                conditional.append(dict(scope=scope,domain=dom,activity_band=level,ref=ref,**contrast(vv[name],vv[ref])))
        for dom,g in t.groupby('domain'):
            for file,d1 in g.groupby('file'):
                a=d1.groupby('rate').mean(numeric_only=True)
                if not {1,2}.issubset(a.index):continue
                for ref in ['BIV','spectral_history','exact12_42','neural/mixed/xonly/42','neural/mixed/raw/42']:
                    g1=a.at[1,ref]-a.at[1,name];g2=a.at[2,ref]-a.at[2,name]
                    out.append(dict(scope=scope,domain=dom,file=file,ref=ref,gain_rate1=g1,gain_rate2=g2,gain_change=g2-g1,q_advantage_rate1=-a.at[1,'qgap'],q_advantage_rate2=-a.at[2,'qgap'],q_winner_switch=a.at[1,'qgap']*a.at[2,'qgap']<0))
    pd.DataFrame(out).to_csv(ROOT/f'{role}_within_file_cadence.csv',index=False)
    pd.DataFrame(conditional).to_csv(ROOT/f'{role}_observed_strata.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role');p.add_argument('plan',nargs='?');a=p.parse_args()
    if a.role=='fit':fit_cutpoints()
    else:compare(a.role,a.plan)
