"""Measure last-observed-frame persistence on the exact refresh schedules."""
import numpy as np
import pandas as pd
import torch
from .data import OUT,CACHE,read_json
from .analyze import pairs


def run():
    records=[]
    for role in ('assessment','external'):
        for l in read_json(OUT/'selection.json')['C']:
            sub=OUT/'online'/role/str(l)/'Native'
            meta=pd.read_csv(sub/'0.csv.gz')
            v=np.load(sub/'0.npz')['v']
            rows=[]
            for name, group in meta.groupby('file'):
                x,_=torch.load(CACHE/(name+'.pt'))
                for idx in group.index:
                    k=meta.loc[idx,'start']//20
                    last=x[k,:,-1:].double()
                    truth=x[k+1:k+1+l//20].double()
                    err=float((truth-last).square().mean())
                    rows.extend([(name,'persistence',err),(name,'Native',v[idx,...,0].mean())])
            q=pairs(pd.DataFrame(rows,columns=['file','arm','mse']),['Native'])[0]
            records.append(dict(L=l,role=role,**q))
    pd.DataFrame(records).to_csv(OUT/'online-persistence.csv',index=False)

if __name__=='__main__':run()
