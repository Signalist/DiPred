"""Offline attribution to the direction from Native toward the last observed field."""
import sys
import numpy as np
import pandas as pd
import torch
from .data import OUT,CACHE,CFG,get,setup


def run(role):
    rows=[]
    for l in CFG['lengths']:
        (h,b,y),ids,_=get(role,l)
        n=l//20
        for seed in CFG['seeds']:
            src=CACHE/'issued/open'/role/str(l)/'direct'/(str(seed)+'.f32')
            z=np.memmap(src,mode='r',dtype=np.float32,shape=(len(h),n,2,20,32,64))
            for j,(name,re,start,common) in enumerate(ids):
                pull=h[j,:, -1:].double()-b[j].double()
                update=torch.as_tensor(np.array(z[j]),device=b.device).double()-b[j].double()
                e=y[j].double()-b[j].double()
                coef=(pull*update).sum()/pull.square().sum().clamp_min(1e-30)
                par=coef*pull;orth=update-par
                gains=[float((2*d*e-d*d).mean()) for d in (par,orth,pull,update)]
                assert abs(gains[0]+gains[1]-gains[-1])<1e-12
                rows.append(dict(file=name,start=start,seed=seed,L=l,common=common,before=float(e.square().mean()),
                     parallel=gains[0],orthogonal=gains[1],last_frame=gains[2],total=gains[3]))
    t=pd.DataFrame(rows);t.to_csv(OUT/('direction-'+role+'.csv.gz'),index=False)
    g=t.groupby(['file','L'])[['before','parallel','orthogonal','last_frame','total']].mean().groupby('L').mean()
    table=(100*g.div(g.before,axis=0)).round(2).to_string()
    print('\n'.join(line.rstrip() for line in table.splitlines()))


if __name__=='__main__':setup();run(sys.argv[1])
