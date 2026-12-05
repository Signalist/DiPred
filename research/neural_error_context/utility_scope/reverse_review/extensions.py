"""Source receipt analysis of the declared sign-reflection and spatial follow-ups."""
import pandas as pd
import numpy as np
from mix import HERE,REV
def run():
    result=[]
    for pattern in ('expanded_signstress_*_windows.csv.gz','spatial_*_windows.csv.gz'):
        for p in sorted(REV.glob(pattern)):
            name=p.name.replace('_windows.csv.gz','');curve=REV/(name+'_curve.csv')
            if not curve.exists():continue
            c=pd.read_csv(curve);budget=int(name.split('_')[-1])
            if not len(c)==budget+1:continue
            raw=pd.read_csv(p)
            if 'base' not in raw:raise RuntimeError(str(raw.columns))
            idx=['role','domain','file'];by=raw.groupby(idx)[['mse','base']].mean().groupby(idx[:2]).mean()
            col='validation' if 'validation' in c else 'criterion';best=float(c[col].min())
            criterion=float(np.log((by.mse/by.base).groupby('role').mean()).mean())
            assert abs(criterion-best)<1e-6,(name,criterion,best)
            result.extend(dict(name=name,steps=budget,criterion=criterion,role=r,domain=d,mse=a.mse,ratio=a.mse/a.base) for (r,d),a in by.iterrows())
    pd.DataFrame(result).to_csv(HERE/'followup_receipt_summary.csv',index=False)
if __name__=='__main__':run()
