"""Aggregate full cohorts; seed and origin are repeated measures within a trajectory."""
from pathlib import Path
import numpy as np
import pandas as pd
from research.physical_state.data import ROLES, OUT as LEGACY
from .fit import OUT

METRICS = ['mse','mean','dynamic','high_k','high_t','tail','phase_dynamic','increment','boundary']
OLD = ['base/native','base/simple_s109','ts/TS','base/corr','cl/CL-7','cl/CL-42','cl/CL-109',
       'common/shared','delay/physical','delay/direct','long/reference']

def average(values):
    x = np.asarray(values)
    return float(x.mean()) if np.isfinite(x).all() else np.inf

def assemble():
    files, curves, stability = [], [], []
    for role in ROLES:
        for proto in 'AB':
            parts=[f'long-{role}-{proto}']
            if proto=='B':parts.append(f'transition-{role}')
            for prefix in parts:
                d=pd.read_csv(OUT/(prefix+'-blocks.csv.gz'))
                frames=pd.read_csv(OUT/(prefix+'-frames.csv.gz'))
                d['method']=d.arm.str.split('/').str[0]
                for method, sub in d.groupby('method'):
                    issue=sub.groupby(['arm','file','start','block']).agg(
                        complete=('mse',lambda v:np.isfinite(v).all()), flagged=('failed','max'))
                    runs=issue.groupby(level=[0,1,2]).agg({'complete':'all','flagged':'max'})
                    stability.append(dict(role=role,protocol=proto,method=method,
                        full_180=int(runs.complete.sum()),origin_seed_runs=len(runs),
                        published=int(issue.complete.sum()),scheduled=len(issue),
                        flagged_runs=int(runs.flagged.sum())))
                group=['arm','file']
                g=d.groupby(group)
                f=g[[k for k in METRICS if k!='tail']].agg(average)
                f['tail']=d[d.block>=7].groupby(group).mse.agg(average)
                f['flagged_blocks_channels']=g.failed.sum()
                files.append(f.reset_index().assign(protocol=proto,role=role))
                curves.append(frames.groupby(['arm','frame','file']).mse.agg(average).groupby(
                    ['arm','frame']).agg(average).rename('mse').reset_index().assign(protocol=proto,role=role))
    files=pd.concat(files)
    pd.DataFrame(stability).to_csv(OUT/'stability.csv',index=False)
    files.to_csv(OUT/'new-seed-files.csv.gz',index=False)
    curves=pd.concat(curves)
    curves.to_csv(OUT/'lead-curves.csv.gz',index=False)
    files['method']=files.arm.str.split('/').str[0]
    files=files.groupby(['role','protocol','file','method'])[METRICS].agg(average).reset_index()
    old=pd.read_csv(LEGACY/'file-scores.csv.gz')
    old=old[old.method.isin(OLD)]
    data=pd.concat([files,old],ignore_index=True)
    data.to_csv(OUT/'paired-files.csv.gz',index=False)
    return data

def comparisons(data):
    rows=[]
    for (role,proto),s in data.groupby(['role','protocol']):
        group={k:v.set_index('file').sort_index() for k,v in s.groupby('method')}
        contrasts={'coupled':['direct','mean','reference','base/simple_s109','ts/TS','cl/CL-7','delay/physical'],
            'spectral':['spectral_direct','reference','context','past_pca','shuffle','base/simple_s109','ts/TS','cl/CL-7','delay/physical'],
            'context':['reference'], 'state':['context','direct_state','past_pc','shuffle_state','reference','cl/CL-7']}
        n=group['reference'].shape[0]
        rng=np.random.default_rng(20261208)
        ids=rng.integers(0,n,(5000,n))
        for target,refs in contrasts.items():
            if target not in group:continue
            a=group[target]
            for ref in refs:
                b=group[ref]
                assert a.index.equals(b.index)
                for metric in METRICS:
                    x=a[metric].to_numpy(); y=b[metric].to_numpy()
                    if np.isnan(y).all():continue  # archived metric unavailable
                    assert not (np.isnan(x).any() or np.isnan(y).any())
                    if np.isfinite(x).all() and np.isfinite(y).all():
                        gain=100*(1-x.mean()/y.mean())
                        draws=100*(1-x[ids].mean(1)/y[ids].mean(1))
                        sorted_draws=np.sort(draws)
                        lo,hi=sorted_draws[[125,4874]]
                    else:
                        # A relative effect and its interval require finite cohort risks.
                        gain=lo=hi=np.nan
                    rows.append(dict(role=role,protocol=proto,target=target,reference=ref,metric=metric,
                        gain=gain,lo=lo,hi=hi,wins=int((x<y).sum()),files=n,
                        candidate_value=x.mean(),reference_value=y.mean(),
                        nonfinite_candidate=int((~np.isfinite(x)).sum()),
                        nonfinite_reference=int((~np.isfinite(y)).sum())))
    pd.DataFrame(rows).to_csv(OUT/'contrasts.csv',index=False)

def headroom():
    rows=[]
    for p in sorted(OUT.glob('observability-*.csv.gz')):
        d=pd.read_csv(p)
        rows.append(dict(role=d.role.iloc[0],protocol=d.protocol.iloc[0],
            oracle_pct=100*(1-d.oracle.mean()/d.context.mean()),
            fixed_cosine_oracle_pct=100*(1-d.fixed_cosine_oracle.mean()/d.context.mean()),
            causal_pct=100*(1-d.actual.mean()/d.context.mean()),
            optimum_shared_scalar=d.target_dot_issued.sum()/d.issued_energy.sum(),
            oracle_scalar_per_block_pct=100*(d.target_dot_issued**2/d.issued_energy.clip(lower=1.e-30)).mean()/d.context.mean(),
            oracle_scalar_shared_pct=100*(d.target_dot_issued.mean()**2/d.issued_energy.mean())/d.context.mean(),
            positive_direction=(d.target_dot_issued>0).mean()))
    pd.DataFrame(rows).to_csv(OUT/'headroom.csv',index=False)

if __name__=='__main__':
    headroom()
    comparisons(assemble())
