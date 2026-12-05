"""Extract the comparisons fixed in the prospective protocol, including dissatisfied controls."""
from pathlib import Path
import pandas as pd
from review_facility import HERE,PRIMARY,SPATIAL,gain,REV
ORDINARY=['native','simple_refit','plain_strong_900','linear','fforma6','empirical','H','T','wide_antithetic32','mix_expanded_global','mix_expanded_ridge','mix_expanded_logit','obs_expanded_affine_42_1200','obs_expanded_direct_42_1200']
def panel(role):
    folder=HERE/f'{role}_paired.csv.gz'
    if not folder.exists():return
    f=pd.read_csv(folder);parts=[]
    for c,grp in f.groupby('candidate'):
        if c==PRIMARY:
            names=ORDINARY+[f'obs_expanded_{p}_42_1200' for p in ('history','power','raw','persistence','library','mismatch')]+['obs_wake_signed_42_1200']
        elif c.startswith('spatial'):
            _,_,seed,steps=c.split('_')
            names=[f'spatial_{p}_{seed}_{steps}' for p in ('none','absolute','drift','mismatch','history')]
            if c==SPATIAL:names+=ORDINARY
        else:names=['phase_direct_42_900','phase_time_history_42_900','phase_warp_42_900']+ORDINARY
        parts.append(grp[grp.reference.isin(names)])
    pd.concat(parts).to_csv(HERE/f'{role}_primary_controls.csv.gz',index=False)
    z=pd.read_csv(HERE/f'{role}_absolute.csv')
    if (REV/f'{role}_absolute.csv').exists():
        orig=pd.read_csv(REV/f'{role}_absolute.csv')
        a=z.merge(orig,on=['scope','arm'],validate='one_to_one',suffixes=('_new','_original'))
        for met in ['mse','mean_field','dynamic','lag1','lag4','first']:
            import numpy as np
            assert np.allclose(a[met+'_new'],a[met+'_original'],rtol=1e-9,atol=1e-14),met
    queries=pd.read_csv(HERE/f'{role}_query_means.csv')
    metrics=[]
    for (scope,query),grp in queries.groupby(['scope','query']):
        costs=grp.set_index('arm').normalized_crps
        for c,g in [(PRIMARY,['obs_expanded_library_42_1200','obs_expanded_history_42_1200','mix_expanded_logit','fforma6']),
                    (SPATIAL,['spatial_none_42_1200','spatial_history_42_1200','mix_expanded_logit','fforma6']),
                    ('phase_time_42_900',['phase_direct_42_900','fforma6'])]:
            for ref in g:
                metrics.append(dict(scope=scope,query=query,candidate=c,reference=ref,candidate_normalized_crps=costs[c],ref_normalized_crps=costs[ref],gain=gain(costs[c],costs[ref])))
    pd.DataFrame(metrics).to_csv(HERE/f'{role}_probability_pairs.csv',index=False)
if __name__=='__main__':
    for role in ('ntnu','meshgraphnets'):panel(role)
