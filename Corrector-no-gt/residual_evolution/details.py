"""Track-paired diagnostic and external-cohort tables supplementary to autonomous rollout scores."""
import json
import numpy as np
import pandas as pd
from .core import OUT
from .analyze import paired


def summarize():
    diag=pd.concat([pd.read_csv(p) for p in OUT.glob('position_diagnostic_*.csv')])
    diag=diag[diag['first']<=200]
    rows=[]
    for method,s in diag.groupby('method'):
        v=s.groupby('file').mean(numeric_only=True)
        for arm in ['direction','scale','oracle_scale']:
            rows.append(dict(method=method,operation=arm,**paired(v[arm],v.unchanged),
                overlap=v.overlap.mean(),time_change=v.change_cos.mean(),first_diff=v.diff_cos.mean(),
                location_change=v.location_change.mean()))
    pd.DataFrame(rows).to_csv(OUT/'position_summary.csv',index=False)
    direction=pd.concat([pd.read_csv(p) for p in OUT.glob('directional_common_*.csv.gz')])
    rows=[]
    for span,sel in [('first20',direction['first']==1),('21-200',direction['first'].between(21,200)),
                     ('mean200',direction['first']<=200),('201-400',direction['first']>200)]:
        for region,s in direction[sel].groupby('region'):
            for lead,part in [('all',s)]+[(str(k),v) for k,v in s.groupby('lead')]:
                v=part.groupby('file').mean(numeric_only=True)
                for ref in ['minus','center']:
                    rows.append(dict(span=span,region=region,lead=lead,reference=ref,**paired(v.plus,v[ref])))
    pd.DataFrame(rows).to_csv(OUT/'directional_summary.csv',index=False)
    logs=[]
    for path in OUT.glob('training_*csv'):
        _,arm,seed=path.stem.split('_')
        s=pd.read_csv(path)
        logs.append(dict(arm=arm,seed=seed,updates=len(s),lambda_value=s.strength.iloc[0],
                         valid=s.valid.mean() if 'valid' in s else np.nan,
                         min_valid=s.valid.min() if 'valid' in s else np.nan,
                         rank=s.effective_rank.mean() if 'effective_rank' in s else np.nan,
                         grad_ratio=s.gradient_ratio.median() if 'gradient_ratio' in s else np.nan))
    pd.DataFrame(logs).to_csv(OUT/'sensitivity_summary.csv',index=False)
    ext=OUT/'external_windows.csv.gz'
    if not ext.exists():return
    d=pd.read_csv(ext)
    rows=[];scores=[]
    for span,s in [('first20',d[d['first']==1]),('21-80',d[d['first']>1]),('mean80',d)]:
        for scope,part in [('average',s)]+[(str(seed),s[s.seed==seed]) for seed in [42,109,7]]:
            if scope in ('109','7'):
                part=pd.concat([part,s[s.method.isin(['native','analogsplit','analogdiagonal'])]])
            g=part.groupby(['method','re']).mean(numeric_only=True).reset_index()
            for nm,t in g.groupby('method'):
                scores.append(dict(span=span,scope=scope,method=nm,**t.drop(columns=['method','seed','first','burst','re']).mean().to_dict()))
            for a,refs in [('direction_plus',['direction_minus','direction_energy','direction_shuffle','direction_fixed','direction_shared','distill','analogsplit','native']),('distill',['frame_norm','A','analogsplit','flat'])]:
                for met in ['mse','mean_error','fluct_error','phase','loc_tv','jump_mse']:
                    pv=g.pivot(index='re',columns='method',values=met)
                    for b in refs:
                        diff=paired(pv[a],pv[b],met=='phase')
                        by_condition=(pv[a]-pv[b] if met=='phase' else 100*(1-pv[a]/pv[b]))
                        rows.append(dict(span=span,scope=scope,method=a,reference=b,metric=met,
                            **diff,mean_relative_per_re=by_condition.mean(),by_re=json.dumps(by_condition.round(6).to_dict())))
    pd.DataFrame(rows).to_csv(OUT/'external_paired.csv.gz',index=False)
    pd.DataFrame(scores).to_csv(OUT/'external_scores.csv',index=False)


if __name__=='__main__':summarize()
