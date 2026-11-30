"""Compare the high-precision common-history diagnostic with the frozen physical releases."""
import numpy as np
import pandas as pd
from .io_data import RESULTS,SEEDS
from .targets import COHORTS
from .analyze import paired,PERIODS


def run():
    rows=[]
    for domain in COHORTS:
        for source in ('cylinder','naca'):
            parts=[]
            for seed in SEEDS:
                data=pd.read_csv(RESULTS/f'precision_{domain}_{source}_{seed}.csv.gz')
                raw=pd.read_csv(RESULTS/f'common_audit_{domain}_fno_{source}_{seed}.csv.gz')
                keys=['file','re','start','first']
                joined=data.merge(raw,on=keys,validate='one_to_one')
                assert len(joined)==len(raw)==len(data)
                parts.append(joined.assign(seed=seed))
            d=pd.concat(parts)
            for name,(lo,hi) in PERIODS.items():
                v=d[d['first'].between(lo,hi)]
                rr=v.groupby(['re','file'])[['plus','minus','energy','delta_loss','signed_contribution','normalized_plus','normalized_minus','direction_cosine','direction_rms_over_truth']].mean().groupby('re').mean()
                x=paired(rr.plus,rr.minus)
                rows.append(dict(domain=domain,source=source,span=name,**x,
                    frozen_delta_over_fp64_reference_pct=100*rr.delta_loss.mean()/rr.minus.mean(),
                    frozen_signed_over_fp64_reference_pct=100*rr.signed_contribution.mean()/rr.minus.mean(),
                    fixed_scale_effect=paired(rr.normalized_plus,rr.normalized_minus)['effect'],
                    direction_cosine=rr.direction_cosine.mean(),direction_rms_over_truth=rr.direction_rms_over_truth.mean(),
                    identifiable_windows=int(v.direction_cosine.notna().sum()),windows=len(v),undefined_norm_match=int(v.energy.isna().sum()),
                    max_normalized_mean=float(v.mean_gap.max()),max_normalized_energy=float(v.energy_gap.max()),
                    max_normalized_matched=float(v.matched_gap.max())))
    pd.DataFrame(rows).to_csv(RESULTS/'precision_summary.csv',index=False)


if __name__=='__main__':
    run()
