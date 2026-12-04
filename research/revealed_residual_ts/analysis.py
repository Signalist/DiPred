"""Online harm and generalization, paired lead effects, and physical reconstruction diagnostics."""
import numpy as np
import pandas as pd
from .data import CFG,OUT,json

def main():
    alignment=[]
    for phase in ('fixed','online'):
        scores=pd.read_csv(OUT/f'scores-{phase}.csv').query("period=='warm'")
        for role,g in scores.groupby('role'):
            v=g.set_index('model');raw=v.loc['raw','mse'];direct=v.loc['direct','mse']
            for m,row in v.iterrows():
                energy=row.corr_power
                a=raw-row.mse+energy
                alignment.append(dict(phase=phase,role=role,model=m,issue_A=a,issue_Q=energy,
                    issue_cos=a/(2*np.sqrt(raw*energy)) if energy else np.nan,relative_A=row.A,relative_Q=row.Q,
                    relative_cos=row.A/(2*np.sqrt(direct*row.Q)) if row.Q else np.nan))
    pd.DataFrame(alignment).to_csv(OUT/'alignment.csv',index=False)
    results=[]
    for phase,roles in [('tune',['selection']),('online',['locked12','historical22','short'])]:
        for role in roles:
            for seed in CFG['seeds']:
                g=pd.read_csv(OUT/'frames'/f'{phase}-{role}-{seed}.csv.gz')
                errors=g.groupby(['file','window','model']).mse.mean().unstack('model')
                u=pd.read_csv(OUT/f'updates-{phase}-{role}-{seed}.csv.gz')
                for (file,k),v in u.groupby(['file','model']):
                    fixed=k.split('_')[0]
                    es=errors.loc[file]
                    for r in v.itertuples():
                        if r.window+1 not in es.index:continue
                        change=es.loc[r.window+1,fixed]-es.loc[r.window+1,k]
                        shadow=fixed+'_no_last'
                        isolated=(es.loc[r.window+1,shadow]-es.loc[r.window+1,k]) if shadow in es else np.nan
                        results.append(dict(isolated_next_gain=isolated,
                                history_better_isolated_worse=(float(r.before>r.after and isolated<0) if np.isfinite(isolated) else np.nan),
                                phase=phase,role=role,seed=seed,file=file,model=k,update=r.window,
                                history_reduction=r.before-r.after,next_gain=change,seconds=r.seconds,
                                history_better_next_worse=(r.before>r.after and change<0)))
    d=pd.DataFrame(results);d.to_csv(OUT/'online-next-window.csv.gz',index=False)
    stats=['history_reduction','next_gain','isolated_next_gain','seconds','history_better_next_worse','history_better_isolated_worse']
    d.groupby(['phase','role','model','file'])[stats].mean().groupby(level=[0,1,2]).mean().to_csv(OUT/'online-harm.csv')
    rows=[]
    for phase in ('fixed','online'):
        a=pd.read_csv(OUT/f'file-lead-{phase}.csv.gz')
        for (role,lead),v in a.groupby(['role','lead']):
            p=v.groupby(['model','file']).mse.mean().unstack(0)
            refs=[('direct','b1'),('mean','direct'),('direct','none'),('direct','equiv'),('ts','direct'),('guided','ts')] if phase=='fixed' else [('ts_online','ts'),('direct_online','direct')]
            for model,ref in refs:
                x=p[ref].values;y=p[model].values
                ix=np.random.default_rng(1533).integers(len(x),size=(5000,len(x)))
                boot=100*(1-y[ix].mean(1)/x[ix].mean(1))
                rows.append(dict(phase=phase,role=role,lead=lead,model=model,ref=ref,gain=100*(1-y.mean()/x.mean()),
                                 lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
    pd.DataFrame(rows).to_csv(OUT/'paired-lead.csv',index=False)
    probes=[]
    for role in ('fit','selection','locked12','historical22','short'):
        v=pd.read_csv(OUT/f'origin-reset-{role}.csv.gz')
        z=v.groupby(['file','relation','channel'])[['pearson','field_difference','history_power','next_power']].mean()
        probes.append(z.groupby(level=[1,2]).mean().reset_index().assign(role=role))
    pd.concat(probes).to_csv(OUT/'origin-reset-summary.csv',index=False)
    q=pd.read_csv(OUT/'known-guidance.csv.gz')
    q[q.step>=0].groupby(['time','file'])[['known_mse','future_grad_rms','history_change_reverse_future','history_change_reverse_past']].mean().groupby(level=0).mean().to_csv(OUT/'gradient-summary.csv')
    q[q.step<0].groupby(['seed','file'])[['known_fixed','known_guided','future_fixed','future_guided','prediction_change']].mean().groupby(level=0).mean().to_csv(OUT/'guidance-summary.csv')
    dispersion=[]
    for role in ('selection','locked12','historical22','short'):
        for seed in CFG['seeds']:
            q=pd.read_csv(OUT/f'dispersion-{role}-{seed}.csv.gz').query('window>1')
            dispersion.append(q.groupby(['file','arm'])[['mse','spread','expected_draw_mse']].mean().reset_index().assign(role=role,seed=seed))
    pd.concat(dispersion).groupby(['role','arm'])[['mse','spread','expected_draw_mse']].mean().to_csv(OUT/'dispersion-summary.csv')
if __name__=='__main__':main()
