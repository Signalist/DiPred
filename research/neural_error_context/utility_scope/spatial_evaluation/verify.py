"""Identify same physical windows and audit old scores with a complete key, including cadence and member."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;SCOPE=HERE.parent;V5=SCOPE.parent;REV=SCOPE/'reverse_observer'

def original(role):
    paths=[SCOPE/(role+'_point.csv.gz'),SCOPE/'fixed_center'/(role+'_leads.csv.gz'),V5/('spec_orig_'+role+'_leads.csv.gz'),REV/(role+'_leads.csv.gz')]
    if role in ('sim_validation','confirmation','replication'):paths+=[V5/'combination'/('exact_replicated_'+role+'_leads.csv.gz'),V5/('band_'+role+'_leads.csv.gz')]
    return [p for p in paths if p.is_file()]

def keycols(d,v):
    cols=['domain','file','origin','rate','lead'];assert all(k in d and k in v for k in cols)
    if 'member' in d and d.member.notna().any():assert 'member' in v and v.member.notna().all();cols.append('member')
    return cols

def main(tag):
    reports=[];training=[];coverage=[]
    for p in HERE.glob(f'*_{tag}_leads.csv.gz'):
        role=p.name.split('_'+tag+'_leads')[0];d=pd.read_csv(p);count=0
        for old in original(role):
            v=pd.read_csv(old)
            if not all(col in v for col in ('lead','arm','mse','origin','domain','rate')):continue
            cols=keycols(d,v)
            for a,b in [('native','native'),('simple','simple'),('simple_refit','simple_refit'),('linear','linear'),('strong_direct','strong'),('fforma6','fforma6'),('affine','obs_expanded_affine_42_1200'),('direction_signed','obs_expanded_signed_42_1200')]:
                left=d[d.arm==a];right=v[v.arm==b];
                if left.empty or right.empty:continue
                j=left.merge(right,on=cols,suffixes=('_new','_old'),validate='one_to_one');absdiff=np.abs(j.mse_new-j.mse_old);scale=max(float(left.mse.abs().max()),1e-14);rel=float(absdiff.max())/scale if len(j) else None
                reports.append(dict(role=role,new=a,prior=b,prior_table=str(old.relative_to(V5)),full_key=','.join(cols),new_rows=len(left),prior_rows=len(right),matched=len(j),max_abs=absdiff.max() if len(j) else None,max_abs_over_new_peak=rel,complete=len(j)==len(left)==len(right),within_numerical_tolerance=(rel is not None and rel<=3e-5)))
                count+=1
        info={'role':role,'original_files':len(original(role)),'arm_crosschecks':count};coverage.append(info)
        if role not in ('source_selection','sim_validation','valid'):continue
        ks=['role','domain','file','origin','rate']; ks+=['member'] if 'member'in d and d.member.notna().all() else []
        for arm in d.arm.unique():
            if not arm.startswith('spatial_'):continue
            a,seed=arm.split('_')[1:];rec=json.loads((HERE/f'{role}_{tag}.json').read_text());prefix=f'spatial_{a}_{seed}_';weight=[w for w in rec['weights'] if w.startswith(prefix) and w.endswith('.pt')];assert len(weight)==1;tr=REV/(weight[0][:-3]+'_windows.csv.gz')
            if not tr.exists():continue
            t=pd.read_csv(tr);t=t[t.role==role];s=d[d.arm==arm].groupby(ks,as_index=False).mse.mean();m=t.merge(s,on=ks,validate='one_to_one',suffixes=('_saved','_replay'));assert len(m)==len(s)==len(t)
            diff=abs(m.mse_saved-m.mse_replay);rel=diff/m.mse_saved.clip(lower=1e-14);assert rel.max()<2e-4,(role,arm,float(rel.max()));training.append(dict(role=role,arm=arm,windows=len(m),max_absolute=diff.max(),maximum_relative=rel.max()))
    pd.DataFrame(reports).to_csv(HERE/f'archived_replay_{tag}.csv',index=False);pd.DataFrame(training).to_csv(HERE/f'source_receipt_{tag}.csv',index=False);pd.DataFrame(coverage).to_csv(HERE/f'replay_coverage_{tag}.csv',index=False)
    print('compared arrays',len(reports),'source fits',len(training),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='base1200');main(p.parse_args().tag)
