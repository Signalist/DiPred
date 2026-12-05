"""Identify whether group weighting changes conditional use of the two native-derived fields."""
import numpy as np
import pandas as pd
from risk_data import HERE

def main():
    d=pd.read_csv(HERE/'domain_scores.csv')
    full=d[d.arm.isin(['hist_erm','hist_robust','full_erm','full_robust'])]
    pivot=full.pivot(index=['route','seed','fold','status','domain'],columns='arm',values='mse').reset_index()
    for m in ['erm','robust']:
        pivot['gain_full_vs_history_'+m]=100*(1-pivot['full_'+m]/pivot['hist_'+m])
    pivot['gain_robust_vs_erm']=100*(1-pivot.full_robust/pivot.full_erm)
    pivot.to_csv(HERE/'utility_by_family.csv',index=False)
    causal=pd.read_csv(HERE/'native_attribution.csv')
    hc=causal[(causal.status=='held')&causal.arm.str.startswith('full_')].copy()
    hc['gain_with_vs_masked']=100*(1-hc.mse/hc.recomputed_mask)
    hc['gain_with_vs_fixed_weights_masked']=100*(1-hc.mse/hc.frozen_gate_mask)
    hc.to_csv(HERE/'held_native_use.csv',index=False)
    rw=pd.read_csv(HERE/'risk_weights.csv')
    seen=pivot[pivot.status=='seen'].copy().rename(columns={'domain':'group'})
    rr=rw[rw.arm.eq('full_robust')].merge(seen,on=['route','fold','seed','group'],validate='one_to_one')
    rr['relative_to_uniform']=rr.update_weight/rr.groupby(['route','fold','seed']).group.transform('size').pow(-1.)
    rr.to_csv(HERE/'covered_group_tradeoff.csv',index=False)
    rows=[]
    for (route,seed,fold),z in rr.groupby(['route','seed','fold']):
        w=z.update_weight.to_numpy()
        for c in ['gain_full_vs_history_erm','gain_robust_vs_erm']:
            es=z[c].to_numpy()
            rows.append(dict(route=route,fold=fold,seed=seed,quantity=c,pearson=np.corrcoef(w,es)[0,1],families=len(z),
                             highest_weight=z.loc[z.update_weight.idxmax(),'group'],largest_weight=max(w)))
    pd.DataFrame(rows).to_csv(HERE/'weight_association.csv',index=False)
    leads=pd.read_csv(HERE/'by_lead.csv.gz')
    blocks=[]
    for label,sub in [('first',leads[leads.lead==1]),('early5',leads[leads.lead<=5]),('late5',leads[leads.lead>15])]:
        blocks.append(sub.groupby(['route','fold','domain','status','arm','seed']).mse.mean().reset_index().assign(segment=label))
    pd.concat(blocks).to_csv(HERE/'lead_segments.csv',index=False)

if __name__=='__main__':
    main()
