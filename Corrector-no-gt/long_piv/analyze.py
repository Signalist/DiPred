"""Paired inference, after aggregating starts, fits, records and Reynolds conditions."""
import json
import numpy as np
import pandas as pd
from .targets import COHORTS
from .evaluate import SYSTEMS
from .io_data import RESULTS, SEEDS

PERIODS={'first20':(1,20),'mean200':(1,200),'tail200':(161,200),'mean400':(1,400),
         'tail400':(361,400),'mean800':(1,800),'tail800':(761,800)}
PAIRS=(('plus','minus'),('plus','energy'),('plus','shuffle'),('plus','center'),('plus','early'),
       ('plus','late'),('plus','native'),('center','native'),('mean','native'),('scale','native'),
       ('center','mean'),('center','scale'),('center','background'),('background','native'),
       ('common_plus','common_minus'),('common_plus','common_energy'),('native','persistence'),
       ('native','prefix_mean'),('plus','prefix_mean'),('center','prefix_mean'))
METRICS=('mse','mean_error','fluct_error','phase','jump_mse','loc_tv')
DRAWS=8000


def paired(a,b,absolute=False):
    a,b=np.asarray(a),np.asarray(b)
    n=len(a)
    def delta(x,y):
        return x-y if absolute else 100*(1-x/np.maximum(y,1e-30))
    eff=delta(a.mean(),b.mean())
    effects=delta(a,b)
    if n>1:
        ix=np.random.default_rng(6417).integers(0,n,(DRAWS,n))
        draws=delta(a[ix].mean(1),b[ix].mean(1))
        # Bonferroni across the two predeclared time endpoints.
        low,hi,sim_lo,sim_hi=np.quantile(draws,[.025,.975,.0125,.9875])
    else:
        low=hi=sim_lo=sim_hi=np.nan
    return dict(effect=eff,low95=low,high95=hi,sim_low=sim_lo,sim_high=sim_hi,
                n=n,positive=int(sum(effects>0)),mean_per_re=effects.mean())


def read_scores(domain,system):
    parts=[]
    for seed in SEEDS:
        tag=f'{domain}_{system}_{seed}'
        w=pd.read_csv(RESULTS/f'windows_{tag}.csv.gz')
        f=pd.read_csv(RESULTS/f'frames_{tag}.csv.gz')
        keys=['file','start','arm']
        assert not w.duplicated(keys+['first']).any() and not f.duplicated(keys+['lead']).any()
        assert f.groupby(keys).size().eq(800).all() and w.groupby(keys).size().eq(40).all()
        fg=f.assign(first=1+20*((f.lead-1)//20)).groupby(keys+['first']).mse.mean()
        assert np.allclose(fg,w.set_index(keys+['first']).mse.reindex(fg.index),rtol=3e-5,atol=1e-12)
        assert np.allclose(w.mse,w.mean_error+w.fluct_error,rtol=5e-5,atol=1e-12)
        assert np.isfinite(w.select_dtypes('number')).all().all()
        w['seed']=seed
        parts.append(w)
    return pd.concat(parts,ignore_index=True)


def main():
    tables=[];summary=[];pairs=[];conditions=[]
    for domain in COHORTS:
        cheap=None
        src=pd.DataFrame(json.loads((RESULTS/f'sources_{domain}.json').read_text()))
        scale=src[['file','start','prefix_mean_square']]
        for system in SYSTEMS:
            w=read_scores(domain,system)
            if cheap is None:
                cheap=w[w.arm.isin(['persistence','prefix_mean'])].copy()
                assert len(cheap)
            w=w[~w.arm.isin(['persistence','prefix_mean'])]
            base=pd.concat([cheap.assign(seed=s) for s in SEEDS],ignore_index=True)
            w=pd.concat([w,base],ignore_index=True).merge(scale,on=['file','start'],validate='many_to_one')
            w['scaled_mse']=w.mse/w.prefix_mean_square
            w['energy_ratio']=w.pred_energy/w.true_energy.clip(lower=1e-30)
            names=list(METRICS)+['scaled_mse','pred_energy','true_energy','energy_ratio','lag1_pred','lag1_true']
            for span,(lo,hi) in PERIODS.items():
                v=w[w['first'].between(lo,hi)]
                track=v.groupby(['file','re','arm','seed'])[names].mean().reset_index()
                track=track.assign(domain=domain,system=system,span=span)
                tables.append(track)
                for scope,grp in [('average',track)]+[(str(s),track[track.seed==s]) for s in SEEDS]:
                    rr=grp.groupby(['re','file','arm'])[names].mean().groupby(['re','arm']).mean()
                    ss=rr.groupby('arm').mean().reset_index()
                    summary.append(ss.assign(domain=domain,system=system,span=span,scope=scope))
                    for met in (*METRICS,'scaled_mse'):
                        pivot=rr[met].unstack()
                        for arm,ref in PAIRS:
                            if arm not in pivot or ref not in pivot:
                                continue
                            a,b=pivot[arm],pivot[ref]
                            absolute=met=='phase'
                            key=dict(domain=domain,system=system,span=span,scope=scope,metric=met,arm=arm,reference=ref)
                            pairs.append(dict(key,**paired(a,b,absolute)))
                            if scope=='average' and met=='mse':
                                conditions.extend(dict(key,re=re,arm_mse=a[re],ref_mse=b[re],
                                    effect=100*(1-a[re]/max(b[re],1e-30))) for re in a.index)
    pd.concat(tables,ignore_index=True).to_csv(RESULTS/'tracks.csv.gz',index=False)
    pd.concat(summary,ignore_index=True).to_csv(RESULTS/'summary.csv.gz',index=False)
    pd.DataFrame(pairs).to_csv(RESULTS/'comparisons.csv.gz',index=False)
    pd.DataFrame(conditions).to_csv(RESULTS/'by_condition.csv.gz',index=False)


if __name__=='__main__':
    main()
