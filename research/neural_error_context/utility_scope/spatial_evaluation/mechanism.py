"""Relate model differences to physical decomposition and post-score native skill within historical data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent

def main(tag):
    df=pd.read_csv(HERE/f'file_scores_{tag}.csv.gz');sel=df[df.scope=='content_sensitivity'];candidates=[a for a in df.arm.unique() if a.startswith('spatial_signed_')];out=[];strata=[];selection=[]
    for (role,domain),d in sel.groupby(['role','domain']):
        m=d.pivot(index='file',columns='arm',values='mse');native_skill=m.native<m.history_affine
        metrics=['mse','mean_field','dynamic','lag1','lag4','first','early5','late5','fluct_corr','fluctuation'];dom=d.groupby('arm')[metrics].mean()
        for a in candidates:
            for b in ['affine','spatial_none_'+a.split('_')[-1],'spatial_absolute_'+a.split('_')[-1],'spatial_mismatch_'+a.split('_')[-1],'ridge','logit','plain_no_update','native']:
                if b not in dom.index:continue
                gain=dom.loc[b]-dom.loc[a];assert np.isclose(gain.mse,gain.mean_field+gain.dynamic,rtol=.03,atol=1e-9*max(dom.loc[b].mse,1))
                out.append(dict(role=role,domain=domain,candidate=a,reference=b,n_files=len(m),reduction_pct=100*gain.mse/dom.loc[b].mse,mean_field_pp=100*gain.mean_field/dom.loc[b].mse,dynamic_pp=100*gain.dynamic/dom.loc[b].mse,lag1_pct=100*gain.lag1/dom.loc[b].lag1,lag4_pct=100*gain.lag4/dom.loc[b].lag4,first_pct=100*gain['first']/dom.loc[b,'first'],early5_pct=100*gain.early5/dom.loc[b].early5,late5_pct=100*gain.late5/dom.loc[b].late5,delta_fluctuation_corr=dom.loc[a].fluct_corr-dom.loc[b].fluct_corr,relative_fluctuation_energy=dom.loc[a].fluctuation/max(1e-30,dom.loc[b].fluctuation)))
                for name,mask in [('native_beats_history_affine',native_skill),('history_affine_beats_or_ties_native',~native_skill)]:
                    if mask.sum():strata.append(dict(role=role,domain=domain,candidate=a,reference=b,stratum=name,files=int(mask.sum()),native_mse=m.native[mask].mean(),history_affine_mse=m.history_affine[mask].mean(),candidate_mse=m[a][mask].mean(),reference_mse=m[b][mask].mean(),reduction_pct=100*(1-m[a][mask].mean()/m[b][mask].mean()),paired_wins=int((m.loc[mask,a]<m.loc[mask,b]).sum())))
        if role in ('source_selection','sim_validation','valid') and 'fforma6' in dom.index:
            for a,v in dom.mse.items():selection.append(dict(role=role,domain=domain,arm=a,ratio=v/dom.loc['fforma6'].mse))
    pd.DataFrame(out).to_csv(HERE/f'decomposition_{tag}.csv',index=False);pd.DataFrame(strata).to_csv(HERE/f'exploratory_native_strata_{tag}.csv',index=False)
    if selection:
        p=pd.DataFrame(selection).groupby(['role','arm']).ratio.mean().unstack('role');p['source_log_criterion']=np.log(p).mean(axis=1);p['roles_reported']=p.iloc[:,:-1].notna().sum(axis=1);p.to_csv(HERE/f'source_criterion_{tag}.csv');print(p.sort_values('source_log_criterion').head(10).to_string(),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',default='base1200');main(ap.parse_args().tag)
