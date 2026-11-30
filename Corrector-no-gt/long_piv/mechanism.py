"""Attribute common-context risk differences and quantify backbone contrasts after freezing predictions."""
import json
import numpy as np
import pandas as pd
from .io_data import RESULTS,SEEDS
from .analyze import PERIODS,paired
from .targets import COHORTS
from .evaluate import SYSTEMS


def averaged(data,cols):
    return data.groupby(['re','file'])[cols].mean().groupby('re').mean()


def main():
    checks=[];attribution=[];contrasts=[]
    for domain in COHORTS:
        for sys in SYSTEMS:
            w=pd.concat([pd.read_csv(RESULTS/f'windows_{domain}_{sys}_{s}.csv.gz').assign(seed=s) for s in SEEDS])
            a=pd.concat([pd.read_csv(RESULTS/f'common_audit_{domain}_{sys}_{s}.csv.gz').assign(seed=s) for s in SEEDS])
            minus=w[w.arm=='common_minus'][['seed','re','file','start','first','mse']]
            a=a.merge(minus,on=['seed','re','file','start','first'],validate='one_to_one')
            for span,(lo,hi) in PERIODS.items():
                sl=a[a['first'].between(lo,hi)]
                phase=averaged(sl,['mse','delta_loss','mean_contribution','energy_contribution','signed_contribution'])
                denom=phase.mse.mean()
                checks.append(dict(domain=domain,system=sys,span=span,windows=len(sl),
                    failed=int((~sl.original_threshold_pass).sum()),max_normalized_mean=sl.normalized_mean_gap.max(),
                    max_normalized_energy=sl.normalized_energy_gap.max(),
                    mean_pp=100*phase.mean_contribution.mean()/denom,energy_pp=100*phase.energy_contribution.mean()/denom,
                    signed_pp=100*phase.signed_contribution.mean()/denom,total_pp=100*phase.delta_loss.mean()/denom,
                    max_abs_contamination_pct=float((100*(sl.mean_contribution+sl.energy_contribution).abs()/sl.mse.clip(lower=1e-20)).max())))
                v=w[w['first'].between(lo,hi)].groupby(['re','file','arm'])[['mse','mean_error','fluct_error']].mean().groupby(['re','arm']).mean()
                pivot=v.groupby('arm').mean()
                n,c,p=[pivot.loc[k] for k in ('native','center','plus')]
                norm=n.mse
                row=dict(domain=domain,system=sys,span=span,native_mse=norm,
                           total_pp=100*(n.mse-p.mse)/norm,center_mean_pp=100*(n.mean_error-c.mean_error)/norm,
                           center_fluct_pp=100*(n.fluct_error-c.fluct_error)/norm,signed_rollout_pp=100*(c.mse-p.mse)/norm)
                assert abs(row['total_pp']-(row['center_mean_pp']+row['center_fluct_pp']+row['signed_rollout_pp']))<1e-3
                attribution.append(row)
    all_scores=pd.read_csv(RESULTS/'tracks.csv.gz')
    for (domain,span),d in all_scores.groupby(['domain','span']):
        v=d.groupby(['re','system','arm','file']).mse.mean().groupby(['re','system','arm']).mean().unstack()
        for l,r in [('legacy_fno','legacy_dipred'),('fno_cylinder','fno_naca')]:
            left=v.xs(l,level='system');right=v.xs(r,level='system')
            assert left.index.equals(right.index)
            # Difference of pooled percentage effects. Preserve joint resampling of all four risks.
            n=len(left)
            def effect(q):
                return 100*((right.plus.values[q].mean(-1)/right.minus.values[q].mean(-1))-
                            (left.plus.values[q].mean(-1)/left.minus.values[q].mean(-1)))
            est=effect(np.arange(n))
            if n>1:
                ids=np.random.default_rng(6417).integers(n,size=(8000,n))
                low,high=np.quantile(effect(ids),[.025,.975])
            else:
                low=high=np.nan
            contrasts.append(dict(domain=domain,span=span,left=l,right=r,difference_pp=est,low95=low,high95=high,n=n))
    pd.DataFrame(checks).to_csv(RESULTS/'common_attribution.csv',index=False)
    pd.DataFrame(attribution).to_csv(RESULTS/'rollout_attribution.csv',index=False)
    pd.DataFrame(contrasts).to_csv(RESULTS/'backbone_contrasts.csv',index=False)


if __name__=='__main__':
    main()
