"""File-clustered intervals across both cadences, dynamic endpoints and repeat seeds."""
import argparse,json
import numpy as np
import pandas as pd
from report_fields import ROOT,contrast

def run(role):
    plan=json.loads((ROOT/f'freeze_{role}.json').read_text());a=plan['primary']
    d=pd.read_csv(ROOT/f'unified_{role}_point.csv.gz')
    w=ROOT/f'unified_{role}_wide.csv.gz'
    if w.exists():d=pd.concat([d,pd.read_csv(w)],ignore_index=True)
    l=pd.DataFrame(json.loads((ROOT/f'{role}_lineage.json').read_text())['files'])
    d=d.merge(l[['domain','file','unique']],on=['domain','file'],validate='many_to_one')
    group=['domain','file','rate','origin','arm'];assert (d.groupby(group).size()==20).all()
    original=d
    refs=['native','simple_refit','linear','strong','BIV','H','empirical','spectral_history','stack12','fforma12','weighted12_42','exact12_42','dense_multi','wide_antithetic32','neural/mixed/plain_s/42','neural/mixed/raw/42','neural/mixed/blend/42','neural/mixed/xonly/42','neural/mixed/generic/42']
    out=[]
    for scope,sub in [('registered',d),('unique',d[d.unique])]:
        for dom,g in sub.groupby('domain'):
            for seg,slice_ in [('all',g),('first',g[g.lead==1]),('first5',g[g.lead<=5]),('last5',g[g.lead>15])]:
                for metric in (['mse','dynamic','lag1','lag4','mean_field'] if seg=='all' else ['mse']):
                    m=slice_.groupby(['file','arm'])[metric].mean().unstack()
                    for seed in (42,7,109):
                        col='neural/mixed/signed/'+str(seed)
                        if col not in m:continue
                        for ref in set(refs+['neural/mixed/xonly/'+str(seed)]):
                            if ref in m:
                                out.append(dict(scope=scope,domain=dom,metric=metric,segment=seg,seed=seed,arm=col,reference=ref,**contrast(m[col],m[ref])))
    pd.DataFrame(out).sort_values(['scope','domain','metric','segment','seed','reference']).to_csv(ROOT/f'{role}_file_pairs.csv',index=False)
    # Projections have one scalar per original origin and lead grouping; both components are joint.
    if role in ('confirmation','replication'):
        rr=d[d.unique & (d.arm==a)].groupby(['domain','file','rate','origin']).first().reset_index()
        cc=rr.groupby('domain').backbone_gap_oracle.agg(['count',lambda v:(v<0).sum()])
        cc.columns=['unique_windows','q_beats_s_windows'];cc.to_csv(ROOT/f'{role}_oracle_counts.csv')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role');run(p.parse_args().role)
