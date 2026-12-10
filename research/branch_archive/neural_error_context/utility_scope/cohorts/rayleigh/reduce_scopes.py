"""Summarize all issued arms under the registered and fixed content-sensitive cohorts."""
import json
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
SCOPE=HERE.parents[1]

def main():
    files=pd.read_csv(HERE/'cohort_files.csv'); point=pd.read_csv(SCOPE/'convection_point.csv.gz')
    q=pd.read_csv(SCOPE/'convection_probability.csv.gz'); assert q['query'].nunique()==6
    got=point.groupby(['file','member','arm','origin']).size();assert set(got)=={20}
    keys=['file','member']; pf=point.groupby(keys+['arm'],as_index=False)['mse'].mean()
    qs=q.groupby(keys+['arm','query'],as_index=False)[['crps','normalized_crps','pin95','width90','cov90']].mean()
    full=[];law=[]
    for name,mask in [('registered',files.registered),('content_unique',files.content_unique)]:
        keep=files.loc[mask,keys]; tab=pf.merge(keep,validate='many_to_one'); qt=qs.merge(keep,validate='many_to_one'); n=len(keep)
        byfile=tab.pivot(index=keys,columns='arm',values='mse');assert len(byfile)==n
        for arm in byfile:
            base=byfile['matched_affine_1200']; candidate=byfile[arm]
            full.append(dict(scope=name,files=n,arm=arm,mse=candidate.mean(),gain_percent_vs_matched_affine=100*(1-candidate.mean()/base.mean()),file_wins_vs_matched_affine=int((candidate<base).sum())))
        for (arm,query),s in qt.groupby(['arm','query']):
            assert len(s)==n
            law.append(dict(scope=name,files=n,arm=arm,query=query,**s[['crps','normalized_crps','pin95','width90','cov90']].mean().to_dict()))
    pd.DataFrame(full).to_csv(HERE/'point_both_scopes.csv',index=False)
    pd.DataFrame(law).to_csv(HERE/'probability_both_scopes.csv',index=False)
    result=pd.DataFrame(full); print(result.loc[(result.scope=='registered') & result.arm.isin(['fixed_signed_42','fixed_signed_7','fixed_signed_109','matched_affine_1200','fixed_raw_42','fixed_power_42','fixed_history_42','empirical','H','native','simple_refit'])].to_string(index=False));print('scores per scope',result.groupby('scope').size().to_dict(),flush=True)

if __name__=='__main__':main()
