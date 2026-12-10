"""Analysis-only physical-file and cadence decomposition of issued S/Q complementarity."""
import json
import numpy as np
import pandas as pd
import torch
from combine_data import ROOT,device
from multi_combine import make

def main():
    device();tables=[]
    for role in ('fit','source_selection','sim_fit','sim_validation'):
        d=make(role);g=d['gram'].mean((1,2,3,4))
        q,s=g[:,10,10],g[:,11,11];qs=g[:,10,11]
        den=q+s-2*qs
        # residual directions use q-S; oracle alpha is confined to validation diagnostics.
        a=((s-qs)/den.clamp_min(1e-18)).clamp(0,1);oracle=s-2*a*(s-qs)+a.square()*den
        df=pd.DataFrame(d['rows']).assign(role=role,mse_s=s.numpy(),mse_q=q.numpy(),oracle_alpha=a.numpy(),mse_oracle=oracle.numpy(),q_beats_s=(q<s).numpy())
        if 'rate' not in df:df['rate']=1
        tables.append(df)
    f=pd.concat(tables,ignore_index=True);f.to_csv(ROOT/'mix_source_opportunity_windows.csv.gz',index=False)
    cols=['mse_s','mse_q','oracle_alpha','mse_oracle','q_beats_s']
    ff=f.groupby(['role','domain','file','rate'])[cols].mean().reset_index()
    avg=ff.groupby(['role','domain','rate'])[cols].mean().reset_index()
    avg.to_csv(ROOT/'mix_source_opportunity_by_rate.csv',index=False)
    wide=ff.pivot(index=['role','domain','file'],columns='rate',values=['mse_s','mse_q','oracle_alpha'])
    rate1=wide[('mse_q',1)]<wide[('mse_s',1)];rate2=wide[('mse_q',2)]<wide[('mse_s',2)]
    df=pd.DataFrame(dict(q_wins_1=rate1,q_wins_2=rate2,alpha_1=wide[('oracle_alpha',1)],alpha_2=wide[('oracle_alpha',2)])).dropna()
    df['switch']=df.q_wins_1!=df.q_wins_2;df.reset_index().to_csv(ROOT/'mix_source_within_file.csv',index=False)
    print(df.groupby(['role','domain'])[['switch','q_wins_1','q_wins_2']].sum().to_string())
if __name__=='__main__':main()
