"""Compare the precise selected windows with already recorded strong methods."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
REF=HERE.parent/'spatial_evaluation'
ROLES=('source_selection','sim_validation')
IDENTITY=['role','domain','file','origin','rate']
MODELS=['native','simple_refit','ridge','logit','history_affine','spatial_history_42',
        'spatial_signed_42','plain_no_update','strong_direct','fforma6','linear']

def main():
    new=pd.read_csv(HERE/'action_leads.csv.gz')
    new['model']=new.model.replace({'native':'native_action'})
    old=[]
    for r in ROLES:
        keys=pd.read_csv(HERE/f'{r}_selection.csv')
        receipt=pd.read_csv(REF/f'{r}_base1200_identity.csv.gz')
        identical=keys.merge(receipt,on=IDENTITY,validate='one_to_one')
        assert len(identical)==len(keys)
        assert identical.x_sha.eq(identical.digest_x).all() and identical.y_sha.eq(identical.digest_y).all()
        assert identical.native_cache_max_difference.max()<5e-7
        data=pd.read_csv(REF/f'{r}_base1200_leads.csv.gz')
        data=data[data.arm.isin(MODELS)].merge(identical[IDENTITY],on=IDENTITY,validate='many_to_one')
        assert data.groupby(IDENTITY+['arm']).lead.nunique().eq(20).all()
        old.append(data[[*IDENTITY,'lead','mse','arm']].rename(columns={'arm':'model'}))
    raw=pd.concat([new[[*IDENTITY,'lead','mse','model']],*old],ignore_index=True)
    assert not raw.duplicated(IDENTITY+['model','lead']).any()
    file=raw.groupby(['role','domain','file','model']).mse.mean()
    core=file.groupby(level=['role','domain','model']).mean()
    core.to_csv(HERE/'matched_absolute.csv')
    result=[]
    for (r,d),m in file.groupby(level=['role','domain']):
        p=m.unstack('model')
        a=p['stage_relation'].to_numpy()
        ix=np.random.default_rng(9982).integers(0,len(a),size=(5000,len(a)))
        for name in p:
            b=p[name].to_numpy()
            gain=100*(1-a.mean()/b.mean())
            lo,hi=np.quantile(100*(1-a[ix].mean(1)/b[ix].mean(1)),[.025,.975])
            result.append(dict(role=r,domain=d,reference=name,gain=gain,lo=lo,hi=hi,files=len(a)))
    pd.DataFrame(result).to_csv(HERE/'matched_paired.csv',index=False)
    raw.groupby(['role','domain','file','lead','model']).mse.mean().groupby(level=['role','domain','lead','model']).mean().to_csv(HERE/'matched_curves.csv')

if __name__=='__main__':main()
