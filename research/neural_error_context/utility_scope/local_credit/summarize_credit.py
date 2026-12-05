"""Reconcile physical gains, matching, coefficient signs, and development limitations."""
from pathlib import Path
import numpy as np
import pandas as pd
from local_credit_model import HERE
from prepare_credit import ROLES,DEV

def summarize():
    domains=[];oracle=[];pairs=[];diagnostics=[]
    rng=np.random.default_rng(7362)
    for role in (*ROLES,*DEV):
        raw=pd.read_csv(HERE/f'{role}_oracle.csv.gz')
        idc=['role','domain','granularity','file']
        values=[k for k in raw.columns if k=='base' or k.endswith('_bounded') or k.endswith('_upper')]
        sc=raw.groupby(idc)[values].mean().groupby(idc[:-1]).mean()
        for col in values[1:]:sc[col+'_pct']=100*sc[col]/sc.base
        oracle.append(sc.reset_index())
        if role in ROLES[:2]:continue
        df=pd.read_csv(HERE/f'{role}_file.csv.gz');t=df.groupby(['domain','arm']).mean(numeric_only=True)
        for dom,g in t.groupby(level='domain'):
            g=g.droplevel('domain');base=g.loc['fforma6']
            for arm,v in g.iterrows():
                rec=dict(role=role,domain=dom,arm=arm)
                for k in ('mse','dynamic','lag1','lag4','mean_field','first','early','late'):
                    rec[k]=v[k];rec[k+'_gain']=100*(1-v[k]/base[k])
                domains.append(rec)
            files=df[df.domain==dom].pivot(index='file',columns='arm',values='mse')
            for a in ['native1_signed_42','native4_signed_42','history4_plus_native1_signed_42']:
                refs=['fforma6','history4_signed_42','native1_global','native1_four_leads','native1_raw_42','native1_power_42','extra1_signed_42','space1_signed_42','time1_signed_42','extra4_signed_42']
                for ref in refs:
                    x=files[ref].values;y=files[a].values;n=len(y);ix=rng.integers(0,n,(4096,n))
                    lo,hi=np.percentile(100*(1-y[ix].mean(1)/x[ix].mean(1)),[2.5,97.5])
                    pairs.append(dict(role=role,domain=dom,arm=a,ref=ref,files=n,wins=(y<x).sum(),percent=100*(1-y.mean()/x.mean()),lo=lo,hi=hi))
        cf=pd.read_csv(HERE/f'{role}_coefficient_audit.csv.gz')
        co,aa,gg,oo=(cf[k].values for k in ('predicted','dot','energy','bounded_oracle'))
        cf['squared_cost']=co*co*gg;cf['earned_alignment']=2*aa*co
        cf['regret_wrong_sign']=np.where(aa*co<0,2*oo*aa-oo*oo*gg-(2*co*aa-co*co*gg),0)
        cf['regret_same_sign']=np.where(aa*co>=0,2*oo*aa-oo*oo*gg-(2*co*aa-co*co*gg),0)
        cf['truth_signed_amplitude_oracle']=2*np.abs(aa*co)-co*co*gg
        cf['legal_gain']=2*aa*co-co*co*gg;cf['bounded_gain']=2*aa*oo-oo*oo*gg
        cf['oracle_weighted_sign_hit']=np.where(aa*co>0,cf.bounded_gain,0)
        cols=['squared_cost','earned_alignment','regret_wrong_sign','regret_same_sign','truth_signed_amplitude_oracle','legal_gain','bounded_gain','oracle_weighted_sign_hit']
        sx=cf.groupby(['domain','file','arm'])[cols].mean().groupby(['domain','arm']).mean()
        sx['weighted_sign_hit_ratio']=sx.oracle_weighted_sign_hit/sx.bounded_gain
        sx['fraction_bounded_gain_recovered']=sx.legal_gain/sx.bounded_gain
        sx['wrong_sign_share_of_regret']=sx.regret_wrong_sign/(sx.regret_same_sign+sx.regret_wrong_sign).replace(0,np.nan)
        diagnostics.append(sx.reset_index().assign(role=role))
    pd.concat(oracle).to_csv(HERE/'oracle_summary.csv',index=False)
    pd.DataFrame(domains).to_csv(HERE/'credit_domains.csv',index=False)
    pd.DataFrame(pairs).to_csv(HERE/'credit_pairing.csv.gz',index=False)
    pd.concat(diagnostics).to_csv(HERE/'credit_sign.csv',index=False)
if __name__=='__main__':summarize()
