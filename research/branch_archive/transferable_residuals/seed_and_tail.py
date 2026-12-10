"""Seed and tail sensitivities on content-distinct flow fields."""
from pathlib import Path
import pandas as pd
from campaign_tables import paired

ROOT=Path(__file__).resolve().parent

def run():
    ids=pd.read_csv(ROOT/'field_file_lineage.csv')
    for phase in ('settings','paired'):
        keep=ids[(ids.phase==phase)&ids.unique_content_in_sequence][['split','file']]
        raw=pd.read_csv(ROOT/f'{phase}_registered_leads.csv.gz').merge(keep,on=['split','file'],validate='many_to_one')
        per_file=raw.groupby(['split','file','arm'])[['mse','dynamic','lag1','lag4']].mean().reset_index()
        per_file.to_csv(ROOT/f'{phase}_content_unique_file_seed.csv.gz',index=False)
        out=[]
        for domain,df in per_file.groupby('split'):
            for metric in ('mse','dynamic'):
                v=df.pivot(index='file',columns='arm',values=metric)
                for seed in (42,7,109):out.append(dict(split=domain,metric=metric,seed=seed,**paired(v[f'learned_risk_{seed}'],v[f'no_backtest_{seed}'])))
        pd.DataFrame(out).to_csv(ROOT/f'{phase}_content_unique_seed_pairs.csv',index=False)
        articles=[]
        for fam,arms in [('registered',['learned_risk_42','no_backtest_42','biv']),('', ['wide_iid32','separable','axis_pair','scalar32'])]:
            path=ROOT/(phase+('_'+fam if fam else '')+'_queries.csv.gz')
            v=pd.read_csv(path).merge(keep,on=['split','file'],validate='many_to_one')
            if 'reference' in v:v=v[v.reference=='direct']
            articles.append(v[v.arm.isin(arms)])
        scores=pd.concat(articles).groupby(['split','arm','file','query'])[['crps','normalized_crps','pin95','cov90','width90']].mean().groupby(['split','arm','query']).mean()
        scores.to_csv(ROOT/f'{phase}_content_unique_queries.csv')

if __name__=='__main__':run()
