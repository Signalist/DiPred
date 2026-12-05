"""Re-pair the actual cheap learned combination competitors from the earlier v5 study."""
import numpy as np
import pandas as pd
from seven_bank import HERE,V5

def review():
    out=[];rng=np.random.default_rng(8107)
    idx=['domain','rate','file','origin'];cols=['mse','dynamic','lag4']
    for role in ('confirmation','replication'):
        keep=pd.read_csv(HERE/f'{role}_raw.csv.gz');keep=keep[keep.method=='A'][idx]
        p=V5/f'unified_{role}_point.csv.gz'
        pieces=[]
        for d in pd.read_csv(p,usecols=idx+['arm']+cols,chunksize=100000):
            pieces.append(d[d.arm.isin(['fforma6','stack6','weighted12_42','empirical','spectral_history'])])
        earlier=pd.concat(pieces,ignore_index=True).merge(keep,on=idx,validate='many_to_one')
        field=pd.read_csv(HERE.parent/'dynamics'/f'{role}_leads.csv.gz')
        field=field[field.arm=='field_42'].merge(keep,on=idx,validate='many_to_one')
        both=pd.concat([earlier,field],ignore_index=True)
        for dom,g in both.groupby('domain'):
            for rate,sub in [('both',g),*((str(k),v) for k,v in g.groupby('rate'))]:
                files=sub.groupby(['file','arm'])[cols].mean()
                for col in cols:
                    w=files[col].unstack()
                    for ref in w:
                        if ref=='field_42':continue
                        matched=w[['field_42',ref]].dropna()
                        y,x=matched.field_42.values,matched[ref].values
                        boot=rng.integers(0,len(y),size=(4096,len(y)))
                        gain=100*(1-y.mean()/x.mean())
                        lo,hi=np.percentile(100*(1-y[boot].mean(1)/x[boot].mean(1)),[2.5,97.5])
                        out.append(dict(role=role,domain=dom,rate=rate,files=len(y),metric=col,reference=ref,field_mse=y.mean(),baseline_mse=x.mean(),gain_percent=gain,lo=lo,hi=hi))
    pd.DataFrame(out).to_csv(HERE/'earlier_field_contrasts.csv',index=False)
if __name__=='__main__':review()
