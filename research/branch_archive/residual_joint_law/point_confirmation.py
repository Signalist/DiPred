"""Average starts and seeds within file before drawing clustered intervals."""
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent

def main():
    records=[]
    for seed in [42,7,109]:
        suffix='' if seed==42 else f'_{seed}'
        d=pd.read_csv(R/f'point{suffix}.csv.gz')
        keys=['split','file','origin','arm','lead']
        f=d.groupby(keys)[['base','net']].sum().reset_index()
        f['mse']=f.base-f.net
        for name,mask in [('all',f.lead>0),('first',f.lead==1),('early',f.lead<=5),('late',f.lead>15)]:
            s=f[mask].groupby(['split','file','arm'])[['base','net','mse']].mean().reset_index()
            records.append(s.assign(seed=seed,segment=name))
    data=pd.concat(records,ignore_index=True)
    data.to_csv(R/'point_trajectory_seed.csv',index=False)
    out=[]
    old=pd.read_csv(R.parent/'reference_error_states'/'windows.csv.gz')
    for (role,arm,seg),part in data.groupby(['split','arm','segment']):
        g=part.groupby('file').mean(numeric_only=True)
        for ref in ['strong','simple','native','linear','unrestricted']:
            if arm==ref:continue
            if ref=='strong':v=g.base
            elif ref=='unrestricted':
                v=data.query('split==@role and arm==@ref and segment==@seg').groupby('file').mse.mean()
            elif seg=='all':v=old.query('split==@role and arm==@ref').groupby('file').mse.mean()
            else:continue
            v=v.loc[g.index].to_numpy()
            ix=np.random.default_rng(2026).integers(len(v),size=(5000,len(v)))
            new=g.mse.to_numpy()
            boot=100*(1-new[ix].mean(1)/v[ix].mean(1))
            lo,hi=np.quantile(boot,[.025,.975])
            out.append(dict(split=role,arm=arm,segment=seg,reference=ref,mse=new.mean(),gain=100*(1-new.mean()/v.mean()),lo=lo,hi=hi,wins=(new<v).sum(),files=len(v)))
    pd.DataFrame(out).to_csv(R/'point_confirmation.csv',index=False)
if __name__=='__main__':main()
