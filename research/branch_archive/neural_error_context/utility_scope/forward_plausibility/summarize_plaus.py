"""Same-source paired file risks, privileged ceilings, ranking and complete measured curves."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plaus_data import HERE,SOURCE
from score_phase import comparisons

K=['role','domain','file']


def reduce(x,cols,keep):
    return x.groupby(K+keep)[cols].mean().groupby(level=['role','domain']+keep).mean().groupby(level=['role']+keep).mean().reset_index()


def main():
    p=pd.read_csv(HERE/'physical_leads.csv.gz')
    files=p.groupby(K+['arm']).mse.mean().reset_index()
    for name in ('spatial_none_42_1200','spatial_signed_42_1200','expanded_direct_42_1200'):
        z=pd.read_csv(SOURCE/(name+'_windows.csv.gz')).groupby(K).mse.mean().reset_index().assign(arm=name)
        files=pd.concat([files,z],ignore_index=True)
    earlier=SOURCE.parent/'phase_repair'
    q=pd.read_csv(earlier/'file_mse.csv.gz');q=q[q.arm.isin(['direct_42_900','direct_42_1800'])]
    files=pd.concat([files,q],ignore_index=True)
    o=pd.read_csv(HERE/'oracle.csv.gz')
    for k in ('tile_oracle','global_oracle','positive_tile_oracle'):
        z=o.groupby(K+['arm'])[k].mean().rename('mse').reset_index();z['arm']=z.arm+'_'+k
        files=pd.concat([files,z],ignore_index=True)
    files.to_csv(HERE/'files.csv.gz',index=False)
    domains=files.groupby(['role','domain','arm']).mse.mean().reset_index()
    domains.to_csv(HERE/'domains.csv',index=False)
    ref=domains[domains.arm=='fforma'].set_index(['role','domain']).mse
    result=[]
    for arm,d in domains.groupby('arm'):
        z=d.set_index(['role','domain']).mse;score=np.exp(np.log((z/ref).groupby('role').mean()).mean())
        result.append(dict(arm=arm,criterion=score,**z.groupby('role').mean().to_dict()))
    pd.DataFrame(result).to_csv(HERE/'scores.csv',index=False)
    pairs=[]
    fs={arm:d for arm,d in files.groupby('arm')}
    for arm in ('mixed','raw','mixed_precondition','local','local_precondition'):
        for test in ('center','direct','direct_plain','temporal','temporal_confidence','amplitude','confidence',
                     'direct_42_900','spatial_none_42_1200','spatial_signed_42_1200',arm+'_tile_oracle'):
            for role,g,lo,hi in comparisons(fs[arm],fs[test],fs['fforma']):
                pairs.append(dict(arm=arm,ref=test,role=role,gain=g,low=lo,high=hi))
    pd.DataFrame(pairs).to_csv(HERE/'paired.csv',index=False)
    rank=pd.read_csv(HERE/'classification.csv.gz')
    kinds=['center','issued_band','exact_power','matched_time','rolled_time']
    for k in kinds:rank[k]=(rank.true_score>rank[k]).astype(float)
    reduce(rank,kinds,['critic']).to_csv(HERE/'ranking_by_source.csv',index=False)
    reduce(o,['cosine','global_oracle','tile_oracle','positive_tile_oracle','mse'],['arm']).to_csv(HERE/'oracle_by_source.csv',index=False)
    g=pd.read_csv(HERE/'gradient_geometry.csv.gz')
    reduce(g,['cosine','oracle_issue','quiet_fraction','error_quiet_fraction','highfreq_fraction','error_highfreq_fraction'],
           ['critic','metric']).to_csv(HERE/'gradient_by_source.csv',index=False)
    c=pd.read_csv(HERE/'coefficients.csv.gz');reduce(c,['alpha_mean','coeff_negative_fraction','only_ascent','reverse'],['arm']).to_csv(HERE/'coef_by_source.csv',index=False)
    reduce(p,['mse','mean_field','dynamic','lag1','lag4','fluctuation','target_fluctuation','fluct_corr','energy','dot'],
           ['arm']).to_csv(HERE/'dynamics.csv',index=False)
    curves=p.groupby(K+['arm','lead']).mse.mean().groupby(level=['role','domain','arm','lead']).mean().reset_index()
    base=curves[curves.arm=='native'][['role','domain','lead','mse']].rename(columns={'mse':'native'})
    curves=curves.merge(base,on=['role','domain','lead'],validate='many_to_one');curves['gain']=100*(1-curves.mse/curves.native)
    curves.to_csv(HERE/'curves.csv',index=False)
    for domain,g in curves.groupby('domain'):
        for k in ('mse','gain'):
            fig,ax=plt.subplots(figsize=(10,4))
            for arm in ('native','center','mixed','local','direct','direct_plain','temporal','confidence'):
                d=g[g.arm==arm].sort_values('lead');assert len(d)==20
                ax.plot(d.lead,d[k]*(1e6 if k=='mse' else 1),label=arm.replace('_',' '))
            ax.set(xlabel='Forecast frame',ylabel='Physical MSE (×10⁻⁶)' if k=='mse' else 'MSE reduction vs Native (%)',title=domain.replace('_',' '))
            ax.legend(ncol=4,fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(HERE/f'{domain}_{k}.png',dpi=120);plt.close(fig)


if __name__=='__main__':main()
