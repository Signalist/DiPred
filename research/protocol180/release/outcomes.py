"""Assemble the release tables without using outer scores for selection."""
import pandas as pd
from ..paths import HERE, load
from ..train import DOMAINS


def main():
    res=HERE/'results'
    lock=load(res/'outer-lock.json')
    summary=[];seeds=[];files=[]
    for task in ('A','B'):
        s=lock[task];p=res/task
        domain=pd.read_csv(p/'domain.csv')
        paired=pd.read_csv(p/'paired.csv')
        t=pd.read_csv(p/'trajectory-seed.csv.gz')
        for arm,rows in domain.groupby('arm'):
            primary=rows[rows.domain.isin(DOMAINS)]
            q=paired[(paired.arm==arm)&(paired.domain=='primary')].iloc[0]
            flags=[role for role in ('primary','reference','simple','examined') if s[role]==arm]
            summary.append(dict(task=task,arm=arm,roles=','.join(flags),physical_mse=primary.issued.mean(),
                           J=q.J,low=q.low,high=q.high,worst=q.worst,
                           worst_domain=primary.loc[primary.gain_reference.idxmin(),'domain'],
                           gain_vs_native=primary.gain_native.mean(),gain_vs_simple=primary.gain_simple.mean(),
                           inherited_pp=primary.inherited_pp.mean(),instant_pp=primary.instant_pp.mean()))
        raw=t.groupby(['domain','arm','seed']).issued.mean().unstack('arm')
        for seed,rows in raw.reset_index('seed').groupby('seed'):
            r=rows.loc[list(DOMAINS)].drop(columns='seed')
            scores=r.div(r[s['reference']],axis=0)
            for arm in scores:
                seeds.append(dict(task=task,arm=arm,seed=seed,J=scores[arm].mean(),worst=scores[arm].max()))
        by_file=t.groupby(['domain','file','arm']).issued.mean().unstack('arm')
        for arm in dict.fromkeys([s['reference'],s['primary'],s['examined'],s['simple']]):
            for (dom,f),row in by_file.iterrows():
                files.append(dict(task=task,domain=dom,file=f,arm=arm,mse=row[arm],
                             vs_reference=100*(1-row[arm]/row[s['reference']]),
                             vs_simple=100*(1-row[arm]/row[s['simple']]),vs_native=100*(1-row[arm]/row.native)))
    pd.DataFrame(summary).to_csv(res/'summary.csv',index=False)
    pd.DataFrame(seeds).to_csv(res/'seeds.csv',index=False)
    pd.DataFrame(files).to_csv(res/'files.csv',index=False)


if __name__=='__main__':main()
