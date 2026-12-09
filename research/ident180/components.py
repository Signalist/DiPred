"""Attribute matched changes to the full-horizon temporal mean and zero-mean error."""
from .common import *
def measure():
    for stage in ('outer','numerical'):
        d=RESULTS/stage/'A';df=pd.read_csv(d/'full-horizon-modes.csv.gz');out=[]
        grouped=df.groupby(['arm','domain','file'])[['temporal_mean','dynamic']].mean()
        for name,base in [('fit_mean','fit_zero'),('fit_full','fit_mean'),('fit_full','fit_shuffle'),
                ('fit_mean','fit_global'),('fit_interior','fit_edge'),('fit_full','fit_zero'),
                ('state_order','state_mean'),('state_mean','A2-spectral')]:
            a=grouped.loc[name].groupby('domain').mean();b=grouped.loc[base].groupby('domain').mean()
            diff=(b-a).div(b.sum(axis=1),axis=0)*100
            for domain,r in diff.iterrows():out.append(dict(arm=name,control=base,domain=domain,
                mean_contribution=r.temporal_mean,dynamic_contribution=r.dynamic,total=r.sum()))
            r=diff.loc[[n for n in DOMAINS if n in diff.index]].mean()
            out.append(dict(arm=name,control=base,domain='primary',mean_contribution=r.temporal_mean,dynamic_contribution=r.dynamic,total=r.sum()))
        pd.DataFrame(out).to_csv(d/'temporal-contributions.csv',index=False)
if __name__=='__main__':measure()
