"""Pair the nested readout with previously issued strong predictors on identical files."""
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
old=pd.read_csv(HERE.parent/'spatial_evaluation/file_scores_base1200.csv.gz')
new=pd.concat([pd.read_csv(p) for p in HERE.glob('*_files.csv')],ignore_index=True)
rows=[]
for (role,domain,scope),part in old[old.role.isin(new.role)].groupby(['role','domain','scope']):
    o=part.pivot(index='file',columns='arm',values='mse')
    n=new[(new.role==role)&(new.domain==domain)].pivot(index='file',columns='arm',values='mse')
    assert set(o.index)<=set(n.index)
    n=n.loc[o.index]
    rel=np.max(abs(n.history_base-o['spatial_history_42'])/o['spatial_history_42'].clip(lower=1e-12))
    assert rel<.003,(role,rel)
    all_scores=n.join(o,how='inner')
    for name in all_scores:
        cand=n['nested_42_1200'].to_numpy();ref=all_scores[name].to_numpy()
        ix=np.random.default_rng(3137).integers(0,len(n),size=(4096,len(n)))
        lo,hi=np.quantile(100*(1-cand[ix].mean(1)/ref[ix].mean(1)),[.025,.975]) if len(n)>1 else (np.nan,np.nan)
        rows.append(dict(role=role,domain=domain,scope=scope,ref=name,files=len(n),file_wins=(cand<ref).sum(),max_relative_shared_history_error=rel,mse=cand.mean(),ref_mse=ref.mean(),gain=100*(1-cand.mean()/ref.mean()),lo=lo,hi=hi))
pd.DataFrame(rows).to_csv(HERE/'comparisons.csv',index=False)
