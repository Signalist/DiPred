"""Paired, shared-window contrasts against the separately implemented dynamics arm."""
import numpy as np
import pandas as pd
from seven_bank import HERE
ROLES=('source_selection','sim_validation','confirmation','replication')

def compare():
    rng=np.random.default_rng(981207);out=[];windows=[]
    identity=['domain','rate','file','origin']
    for role in ROLES:
        self_data=pd.read_csv(HERE/f'{role}_raw.csv.gz')
        published=pd.read_csv(HERE.parent/'dynamics'/f'{role}_leads.csv.gz')
        met=['mse','dynamic','lag1','lag4','mean_field']
        dyn=published.groupby([*identity,'arm'])[met].mean().reset_index().rename(columns={'arm':'method'})
        if (HERE/f'matched_{role}_windows.csv.gz').exists():
            ma=pd.read_csv(HERE/f'matched_{role}_windows.csv.gz').rename(columns={'arm':'method'})
            self_data=pd.concat([self_data,ma],ignore_index=True)
        key=self_data[self_data.method=='A'][identity]
        dyn=dyn.merge(key,on=identity,validate='many_to_one')
        # Check archival/direct score identity before calculating mechanism contrasts.
        match=self_data[self_data.method=='A'].merge(dyn[dyn.method=='A'],on=identity,validate='one_to_one')
        assert len(match)==len(key) and np.abs(match.mse_x-match.mse_y).max()<3e-8
        all_data=pd.concat([self_data,dyn[~dyn.method.isin(self_data.method.unique())]],ignore_index=True)
        if role in ('source_selection','sim_validation'):
            for method in ('field','raw_action','blend'):
                p=HERE.parent/'dynamics'/f'{method}_42_2400_windows.csv'
                if p.exists():
                    d2400=pd.read_csv(p);d2400=d2400[d2400.role==role].copy();d2400['method']=method+'_budget2400'
                    all_data=pd.concat([all_data,d2400],ignore_index=True)
        if role in ('confirmation','replication') and (HERE/f'field_budget_{role}_windows.csv.gz').exists():
            d2400=pd.read_csv(HERE/f'field_budget_{role}_windows.csv.gz')
            all_data=pd.concat([all_data,d2400],ignore_index=True)
        # Never infer an extra physical trajectory from adjacent starts or the second observed cadence.
        for dom,group in all_data.groupby('domain'):
            for rate,sub in [('both',group),*((str(k),v) for k,v in group.groupby('rate'))]:
                files=sub.groupby(['file','method'])[met].mean()
                for m in met:
                    a=files[m].unstack()
                    for candidate in ('field_42','power_42','raw_action_42','field_budget2400'):
                        if candidate not in a:continue
                        for ref in ['power_42','raw_action_42','blend_42','raw_action_budget2400','blend_budget2400','Q','T','seven_global','seven_activity_42','seven_spatial_42','seven_band_42','seven_affine_42','seven_affine_7','seven_affine_109','affine_matched_1200','affine_matched_2400']:
                            if ref not in a or ref==candidate:continue
                            b=a[[candidate,ref]].dropna()
                            if b.empty:continue
                            y,x=b[candidate].values,b[ref].values
                            ix=rng.integers(0,len(b),size=(4096,len(b)))
                            pct=100*(1-y.mean()/x.mean())
                            lo,hi=np.percentile(100*(1-y[ix].mean(1)/x[ix].mean(1)),[2.5,97.5])
                            out.append(dict(role=role,domain=dom,rate=rate,candidate=candidate,baseline=ref,metric=m,files=len(b),candidate_error=y.mean(),baseline_error=x.mean(),gain_percent=pct,lo=lo,hi=hi,candidate_wins=int((y<x).sum())))
        windows.append(all_data[['domain','rate','file','origin','method','mse','dynamic','lag1','lag4']].assign(role=role))
    pd.DataFrame(out).to_csv(HERE/'matched_field_contrasts.csv.gz',index=False)
    pd.concat(windows).to_csv(HERE/'field_control_windows.csv.gz',index=False)

if __name__=='__main__':compare()
