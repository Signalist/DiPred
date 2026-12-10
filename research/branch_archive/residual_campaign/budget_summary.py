"""Pair within each original trajectory. Report both differences and ratio-of-means gains."""
import numpy as np
import pandas as pd
from budget_lib import HERE,ROOT

def byfile():
    q=pd.concat([pd.read_csv(p) for p in sorted(HERE.glob('budget_queries_*.csv.gz')) if 'confirm' not in p.name],ignore_index=True)
    hist=pd.read_csv(ROOT/'base_source_selection_queries.csv.gz')
    scalar=hist.query('arm=="scalar_empirical"').rename(columns={'arm':'model','normalized_crps':'ncrps','cov90':'coverage90'})
    q=pd.concat([q,scalar.assign(step=0,nfe=0)],ignore_index=True)
    cats={'selection':[1,2,3],'transfer':[4,5,6],'peak':[6],'all':[1,2,3,4,5,6]}
    keys=['model','step','nfe','file']
    frames=[]
    for label,qs in cats.items():
        grouped=q[q['query'].isin(qs)].groupby(keys)[['ncrps','pin95','width90','coverage90']].mean().reset_index()
        frames.append(grouped.assign(subset=label))
    a=pd.concat(frames)
    a.to_csv(HERE/'budget_query_files.csv.gz',index=False)
    a.groupby(['model','step','nfe','subset'])['ncrps'].mean().unstack().to_csv(HERE/'budget_query_summary.csv')
    q.groupby(['model','step','nfe','query','file'])[['pin95','width90','coverage90','ncrps']].mean().groupby(
        level=[0,1,2,3]).mean().to_csv(HERE/'budget_tail_summary.csv')
    return a

def calc(ref,model):
    r,m=ref.align(model,join='inner')
    assert len(r) and len(r)==len(ref)
    ix=np.random.default_rng(6039).integers(0,len(r),(10000,len(r)))
    rv,mv=r.values,m.values
    ratio=lambda rm,mm:100*(1-mm/rm)
    val=ratio(rv.mean(),mv.mean())
    lo,hi=np.quantile(ratio(rv[ix].mean(1),mv[ix].mean(1)),[.025,.975])
    diffs=mv-rv
    dlo,dhi=np.quantile(diffs[ix].mean(1),[.025,.975])
    return dict(ref=rv.mean(),score=mv.mean(),gain_pct=val,lo=lo,hi=hi,wins=int((mv<rv).sum()),
                difference=diffs.mean(),difference_lo=dlo,difference_hi=dhi,files=len(r))
def compare(a):
    lookup=a.set_index(['subset','model','step','nfe','file']).ncrps.sort_index()
    rows=[]
    for subset in ('selection','peak','transfer','all'):
        table=lookup.loc[subset]
        for (name,step,nfe), group in table.groupby(level=[0,1,2]):
            if nfe not in (0,4):
                continue
            group=group.droplevel([0,1,2])
            refs=[('correlated_prior',0,0),('joint_prior',0,0),('scalar_empirical',0,0),('correlated_48_full',2400,4),
                  ('white_48_full',2400,4),('correlated_48_full',4800,4),('correlated_48_scale',4800,4)]
            for rn,rs,rnfe in refs:
                if (rn,rs,rnfe) not in table.index.droplevel(3):
                    continue
                rows.append(dict(subset=subset,model=name,step=step,nfe=nfe,reference=rn,refstep=rs,
                                 **calc(table.loc[rn,rs,rnfe],group)))
    pd.DataFrame(rows).to_csv(HERE/'budget_query_pairs.csv',index=False)

def risk(prefix='budget_'):
    pop=pd.read_csv(HERE/(prefix+'population_windows.csv.gz')).groupby(['arm','file']).mean(numeric_only=True)
    mc=pd.read_csv(HERE/(prefix+'mc_windows.csv.gz')).groupby(['arm','k','file']).mean(numeric_only=True)
    rows=[]
    for arm in pop.index.get_level_values(0).unique():
        p=pop.loc[arm]
        for k in (1,8,32):
            rep=mc.loc[arm,k]
            for label,r,m in [('finite_mc_minus_predicted',rep.predicted,rep.observed),
                              ('finite_expected_minus_population',p.population_cross_mse,rep.predicted),
                              ('finite_observed_minus_direct',p.direct,rep.observed)]:
                rows.append(dict(arm=arm,k=k,comparison=label,**calc(r,m)))
        rows.extend(dict(arm=arm,k=0,comparison=label,**calc(p.direct,v)) for label,v in
                    [('population_minus_direct',p.population_cross_mse),('zero_noise_minus_direct',p.zero_mse)])
    pd.DataFrame(rows).to_csv(HERE/(prefix+'risk_pairs.csv'),index=False)

if __name__=='__main__':
    compare(byfile())
    risk()
    if (HERE/'budget_locked_population_windows.csv.gz').exists():
        risk('budget_locked_')
    f=pd.concat([pd.read_csv(p) for p in HERE.glob('budget_fields_*.csv.gz') if 'confirm' not in p.name])
    f.groupby(['model','step','nfe','file']).mean(numeric_only=True).groupby(level=[0,1,2]).mean().to_csv(HERE/'budget_field_summary.csv')
