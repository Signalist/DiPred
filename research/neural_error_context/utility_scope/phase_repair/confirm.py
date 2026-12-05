"""Replicated source risks, fixed external candidates and simpler conditional-time controls."""
import numpy as np
import pandas as pd
from score_phase import comparisons,K
from local_data import HERE


def main():
    f=pd.read_csv(HERE/'file_mse.csv.gz')
    ds={name:z for name,z in f.groupby('arm')}
    time=pd.read_csv(HERE/'time_interventions.csv.gz')
    ds.update({name:z.groupby(K).mse.mean().reset_index() for name,z in time.groupby('arm')})
    def avg(arm):
        return pd.concat([ds[f'{arm}_{s}_900'] for s in (42,7,109)]).groupby(K).mse.mean().reset_index()
    ds['time_3seed']=avg('time');ds['direct_3seed']=avg('direct');ds['warp_3seed']=avg('warp')
    targets={
        'warp_3seed':['direct_3seed','frozen_affine','spatial_none_42_1200'],
        'time_3seed':['direct_3seed','frozen_affine','spatial_none_42_1200','spatial_drift_42_1200','spatial_signed_42_1200','diag_shadow_plain'],
        'time_42_900':['time_removed','time_reversed','time_symmetric','time_global','time_mislocated','global_time_42_900','symmetric_time_42_900','time_history_42_900'],
        'time_42_1800':['direct_42_1800','warp_42_1800'],
        'warp_42_1800':['direct_42_1800'],
        'warp_42_900':['direct_42_900','diag_warp_removed','diag_warp_reversed','diag_warp_mislocated','oracle_grid']}
    rows=[]
    for model,refs in targets.items():
        for other in refs:
            for role,g,lo,hi in comparisons(ds[model],ds[other],ds['fforma']):
                rows.append(dict(model=model,reference=other,role=role,gain=g,lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(HERE/'confirmation.csv',index=False)
    proj=time.groupby(['arm','role','domain','file']).mean(numeric_only=True).groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean()
    proj[['mean_field','dynamic','lag1','lag4','fluctuation','target_fluctuation','fluct_corr','energy','dot','mse']].to_csv(HERE/'temporal_dynamics.csv')
    clk=pd.read_csv(HERE/'clock_by_lead.csv.gz')
    stats=['signed_shift','shift2','spatial_sd','edge_fraction']
    parts=[]
    for name,tab in [('all',clk),('first5',clk[clk.lead<=5]),('last5',clk[clk.lead>15])]:
        parts.append(tab.groupby(K)[stats].mean().groupby(level=[0,1]).mean().reset_index().assign(period=name))
    pd.concat(parts).to_csv(HERE/'clock_domains.csv',index=False)
    tags=['time_42_900','time_42_1800','direct_42_900','direct_42_1800','time_3seed','direct_3seed','warp_3seed',
          'global_time_42_900','symmetric_time_42_900','time_history_42_900','frozen_affine','native','fforma',
          'spatial_none_42_1200','spatial_drift_42_1200','spatial_signed_42_1200','warp_42_900','warp_42_1800','diag_shadow_plain']
    pop=[]
    for tag in tags:
        g=ds[tag].groupby(['role','domain']).mse.mean()
        ff=ds['fforma'].groupby(['role','domain']).mse.mean()
        per=g.groupby('role').mean()
        pop.append(dict(model=tag,criterion=np.exp(np.log((g/ff).groupby('role').mean()).mean()),**dict(per)))
    pd.DataFrame(pop).to_csv(HERE/'headline.csv',index=False)

if __name__=='__main__':
    main()
