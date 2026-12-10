"""Comparisons on original files, with 95% paired file bootstrap intervals."""
import numpy as np
import pandas as pd
from coupled_model import ROOT
from queries import ROOT as OLD


def write():
    learned=[]
    for path in sorted(ROOT.glob('coupled_*_queries.csv.gz')):
        v=pd.read_csv(path)
        seed=int(path.name.split('_')[2])
        v['seed']=seed
        learned.append(v)
    q=pd.concat(learned)
    methodcols=['arm','seed','split','members','query']
    mets=['normalized_crps','pin95','width90','cov90']
    f=q.groupby(methodcols+['file'])[mets].mean().reset_index()
    f.groupby(methodcols)[mets].mean().reset_index().to_csv(ROOT/'coupled_queries_by_split.csv',index=False)
    primary=f.loc[f.members==32].copy()
    primary['method']=primary.arm+'_'+primary.seed.astype(str)
    base=pd.read_csv(OLD/'primary_files.csv.gz').rename(columns={'arm':'method'})
    core=[]
    for sub,sel in [('all',primary['query']>=1),('selection',primary['query']<=3),('transfer',primary['query']>=4),('peak',primary['query']==6)]:
        core.append(primary[sel].groupby(['split','file','method']).normalized_crps.mean().reset_index().assign(subset=sub))
    tab=pd.concat([*core,base])
    # Matched 32-member direct empirical scalar over three independent MC panels.
    sr=pd.read_csv(OLD/'member_repeats.csv.gz')
    sr=sr[sr.arm=='scalar_empirical'].rename(columns={'norm_crps':'normalized_crps'})
    for sub,sel in [('all',sr['query']>=1),('selection',sr['query']<=3),('transfer',sr['query']>=4),('peak',sr['query']==6)]:
        p=sr[sel].groupby(['split','file']).normalized_crps.mean().reset_index().assign(subset=sub,method='scalar32')
        tab=pd.concat([tab,p],ignore_index=True)
    tab.to_csv(ROOT/'coupled_files.csv.gz',index=False)
    tab.groupby(['split','subset','method']).normalized_crps.mean().to_csv(ROOT/'coupled_scores.csv')
    out=[]
    for (split,sub),a in tab.groupby(['split','subset']):
        wide=a.pivot(index='file',columns='method',values='normalized_crps')
        ids=np.random.default_rng(6212).integers(len(wide),size=(5000,len(wide)))
        cand=[m for m in wide if m.startswith(('haar','pixels','mixed_'))]
        for m in cand:
            for b in ('mixed_42','pixels_42','haar_42','scalar32','scalar_empirical','separable','joint','correlated','white'):
                if b==m or b not in wide:continue
                r=wide[b].to_numpy()
                v=wide[m].to_numpy()
                boot=100*(1-v[ids].mean(1)/r[ids].mean(1))
                out.append(dict(split=split,subset=sub,method=m,reference=b,files=len(v),wins=sum(v<r),
                                gain=100*(1-v.mean()/r.mean()),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
    pd.DataFrame(out).to_csv(ROOT/'coupled_pairs.csv',index=False)
    env=[]
    for path in sorted(ROOT.glob('coupled_*_fields.csv.gz')):
        v=pd.read_csv(path)
        v=v[v.members==32].copy()
        v['seed']=int(path.name.split('_')[2])
        v['variogram']=v.filter(like='vs_').mean(axis=1)
        env.append(v)
    fields=pd.concat(env)
    cols=['point_mse','member_mse','marg_crps','pin95','cov90','width90','reg_crps','reg_pin95','reg_width90','mean_field','dynamic','variogram','dot','power','first','early','late']
    fields.groupby(['split','arm','seed','file'])[cols].mean().groupby(['split','arm','seed']).mean().to_csv(ROOT/'coupled_field_scores.csv')


if __name__=='__main__':write()
