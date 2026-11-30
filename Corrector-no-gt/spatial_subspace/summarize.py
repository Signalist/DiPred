"""Descriptive, trajectory-paired effect sizes. Multiple starts and seeds are not extra trajectories."""
import glob
import numpy as np
import pandas as pd
from .common import OUT

PERIODS={'first20':(1,20),'mean200':(1,200),'tail200':(161,200),
         'mean400':(1,400),'tail400':(361,400)}


def band(df):
    return np.select([df['first']==1,df['first']<=200],['first','21-200'],default='201-400')


def paired(a,b,percent=True):
    df=pd.concat([a.rename('a'),b.rename('b')],axis=1).dropna()
    x,y=df.a.values,df.b.values
    ids=np.random.default_rng(431).integers(0,len(x),size=(5000,len(x)))
    calc=lambda v,w:100*(1-v/w) if percent else v-w
    val=calc(x.mean(),y.mean())
    l,h=np.quantile(calc(x[ids].mean(1),y[ids].mean(1)),[.025,.975])
    return dict(effect=val,low=l,high=h,favour=int((x<y if percent else x>y).sum()),trajectories=len(x))


def describe():
    z=pd.concat([pd.read_csv(p) for p in OUT.glob('relations_*.csv') if p.name not in ('relations_summary.csv','relations_paired.csv')])
    z['period']=band(z)
    groups=['split','policy','axis','object','k','period']
    tr=z.groupby(groups+['file']).mean(numeric_only=True).reset_index()
    tr.groupby(groups).mean(numeric_only=True).to_csv(OUT/'relations_summary.csv')
    rows=[]
    for key,v in tr.groupby(groups):
        for ref in ['lag10','shuffle','other_window','same_re_other_file']:
            rows.append(dict(zip(groups,key),comparison=ref,**paired(v.adj,v[ref],False)))
    pd.DataFrame(rows).to_csv(OUT/'relations_paired.csv',index=False)


def projections():
    for fname in ['offline_projection','offline_location']:
        p=OUT/(fname+'.csv')
        if not p.exists():continue
        df=pd.read_csv(p)
        summaries=[]
        contrasts=[]
        for span,(lo,hi) in PERIODS.items():
            z=df[df['first'].between(lo,hi)]
            if z.empty:continue
            tr=z.groupby(['trajectory','object','method','file']).mean(numeric_only=True).reset_index()
            m=tr.groupby(['trajectory','object','method']).mean(numeric_only=True)
            m['span']=span
            summaries.append(m)
            for (traj,obj),s in tr.groupby(['trajectory','object']):
                for metric in ['mse','mse_leads2to20','mean_error','fluct_error']:
                    t=s.pivot(index='file',columns='method',values=metric)
                    for a,b in [('oracle','unprojected'),('oracle','oracle_lag10'),('estimated','unprojected'),
                                ('estimated','prior'),('estimated','pooled'),('oracle_lag1','oracle_lag10')]:
                        contrasts.append(dict(span=span,trajectory=traj,object=obj,metric=metric,method=a,base=b,
                                              **paired(t[a],t[b])))
        pd.concat(summaries).to_csv(OUT/(fname+'_summary.csv'))
        pd.DataFrame(contrasts).to_csv(OUT/(fname+'_paired.csv'),index=False)


def rollout_scores():
    paths=list(OUT.glob('windows_*.csv'))
    if not paths:return
    df=pd.concat([pd.read_csv(p) for p in paths])
    tr=[]
    for span,(lo,hi) in PERIODS.items():
        s=df[df['first'].between(lo,hi)]
        g=s.groupby(['name','seed','group','file']).mean(numeric_only=True).reset_index()
        g['span']=span
        tr.append(g)
    tr=pd.concat(tr)
    tr.to_csv(OUT/'trajectory_scores.csv',index=False)
    m=tr.groupby(['span','name','seed']).mean(numeric_only=True)
    m['energy_ratio']=m.pred_fluct/m.truth_fluct
    m.to_csv(OUT/'closed_loop_summary.csv')
    comparisons=[]
    for span,s in tr.groupby('span'):
        across=s.groupby(['name','file']).mean(numeric_only=True).reset_index()
        for scope,sub in [('paired_seed_average',across)]+[(str(k),v) for k,v in s.groupby('seed')]:
            # Strong baselines are frozen and evaluated once.
            if scope!='paired_seed_average' and scope!='42':
                sub=pd.concat([sub,s[s.name.isin(['native','analogsplit','analogdiagonal'])]])
            for metric in ['mse','mean_error','fluct_error','phase']:
                pv=sub.pivot(index='file',columns='name',values=metric)
                comparisons_now=[('C',q) for q in ['A','B','D','E','analogsplit','analogdiagonal','native']]
                comparisons_now += [('C_lock',q) for q in ['A_lock','B_lock','D_lock','E_lock','analogsplit']]
                # The offline estimator uses A_42. Match every deployment contrast to that seed.
                if scope == '42':
                    for prefix, obj in [('project','remaining'), ('project','raw'), ('location','remaining')]:
                        method=f'{prefix}_{obj}'
                        comparisons_now += [(f'{method}_estimated', q) for q in
                                            ['A','analogsplit',f'{method}_prior',f'{method}_pooled',f'{method}_shrink']]
                    comparisons_now += [('location_remaining_shrink', q) for q in
                                        ['A','analogsplit','location_remaining_shrinkprior','location_remaining_shrinkpooled']]
                for a,b in comparisons_now:
                    if a in pv and b in pv:
                        comparisons.append(dict(span=span,scope=scope,metric=metric,method=a,base=b,
                                             **paired(pv[a],pv[b],metric!='phase')))
    pd.DataFrame(comparisons).to_csv(OUT/'closed_loop_paired.csv',index=False)
    logs=[]
    for p in OUT.glob('training_*.csv'):
        a=pd.read_csv(p)
        if not {'step','strength'}<=set(a):continue
        _,arm,seed=p.stem.split('_')
        logs.append(dict(arm=arm,seed=int(seed),steps=len(a),strength=a.strength.iloc[0],
                gradient_ratio=a.gradient_ratio.median() if 'gradient_ratio' in a else np.nan,
                mean_valid=a.valid.mean() if 'valid' in a else np.nan,
                min_valid=a.valid.min() if 'valid' in a else np.nan,
                mean_rank=a.effective_rank.mean() if 'effective_rank' in a else np.nan,
                mean_gap05=a.gap05.mean() if 'gap05' in a else np.nan,
                last_aux=a.aux.tail(100).mean(),first_aux=a.aux.head(100).mean()))
    pd.DataFrame(logs).to_csv(OUT/'optimizer_summary.csv',index=False)


if __name__=='__main__':
    describe()
    projections()
    rollout_scores()
