"""Sensitivity to prior corrected-model use within both previously opened RealPDE releases."""
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent

def run():
    role=pd.read_csv(HERE.parent/'cohorts/v5_history_files.csv');scores=pd.read_csv(HERE/'file_scores_base1200.csv.gz');scores=scores[(scores.scope=='registered')&scores.role.isin(['confirmation','replication'])];out=[]
    if scores.empty:return
    ids=['role','domain','file'];hist=role.rename(columns={'phase':'role'});sc=scores.merge(hist[ids+['v5_content_unique','status']],on=ids,validate='many_to_one');assert len(sc)==len(scores)
    a=sc[(sc.v5_content_unique) & ~sc.status.isin(['same_file_corrector_fit','same_file_corrector_score','same_content_other_id_corrector'])]
    for (r,dom),sub in a.groupby(['role','domain']):
        g=sub.pivot(index='file',columns='arm',values='mse');v=g['spatial_signed_42']
        for name in g:
            out.append(dict(role=r,domain=dom,files=len(g),reference=name,paired_wins=int((v<g[name]).sum()),candidate_mse=v.mean(),reference_mse=g[name].mean(),gain_percent=100*(1-v.mean()/g[name].mean())))
    counts=a[ids].drop_duplicates().groupby('role').size().to_dict();assert all(counts[k]==v for k,v in {'confirmation':45,'replication':42}.items() if k in counts),counts
    pd.DataFrame(out).to_csv(HERE/'prior_corrector_sensitivity.csv',index=False);print(counts)
if __name__=='__main__':run()
