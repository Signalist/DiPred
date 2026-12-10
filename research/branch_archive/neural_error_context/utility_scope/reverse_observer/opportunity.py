"""Report naturally occurring switches in relative skill within a registered acquisition."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent
PAIRS=[('B','T'),('obs_expanded_signed_42_1200','obs_expanded_history_42_1200'),
       ('spatial_signed_42_1200','spatial_history_42_1200'),
       ('spatial_signed_42_1200','spatial_none_42_1200'),('phase_time_42_900','phase_time_history_42_900'),
       ('native','fixed_history_42'),('plain_strong_900','fixed_history_42')]
def run(role):
    d=pd.read_csv(HERE/f'{role}_point.csv.gz')
    if not len(d):return
    t=d.groupby(['group','file','origin','arm']).mse.mean().unstack()
    raw=[];out=[]
    for a,h in PAIRS:
        q=t[[a,h]].copy()
        q.columns=['candidate','reference'];q['gain']=q.reference-q.candidate
        q['candidate_better']=q.gain>0
        q['oracle']=q[['candidate','reference']].min(1)
        q=q.reset_index();raw.append(q.assign(candidate_arm=a,history_or_control=h))
        for scope,s in [('all',q)]+[(f'condition_{k}',v) for k,v in q.groupby('group')]+[(f'origin_{k}',v) for k,v in q.groupby('origin')]:
            f=s.groupby('file')[['candidate','reference','oracle']].mean();m=f.mean()
            signs=s.groupby('file').candidate_better
            hmin=min(m.candidate,m.reference)
            out.append(dict(role=role,scope=scope,candidate=a,reference=h,files=len(f),windows=len(s),
                            candidate_wins=int(s.candidate_better.sum()),mixed_files=int(signs.nunique().eq(2).sum()),
                            both_origins=int(signs.count().eq(2).sum()),candidate_mse=m.candidate,
                            reference_mse=m.reference,truth_switch_mse=m.oracle,
                            truth_switch_gain_over_better_fixed_pct=100*(1-m.oracle/hmin)))
    pd.concat(raw).to_csv(HERE/f'{role}_skill_windows.csv',index=False)
    pd.DataFrame(out).to_csv(HERE/f'{role}_skill_switches.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+')
    for role in p.parse_args().roles:run(role)
