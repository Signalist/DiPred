"""Post-hoc source-fit clock diagnostic in identical 64-coordinate pooled spaces, strictly offline."""
import json
import numpy as np
import pandas as pd
import torch
from .data import Bases,OUT,ROLES,read_cases,common_tape
from .diagnostics import pooled


def transitions(uv,pair,rows):
    x=pooled(uv).cpu().numpy().reshape(len(rows),10,20,64)
    b=np.concatenate([pooled(v[:,0]).cpu().numpy()[:,None] for v in pair.unbind(1)],1)
    x=x[:,1:]
    r=x-b
    result=[]
    for i,row in enumerate(rows):
        for j in range(1,9):
            t=(7*j+i)%19
            for clock,origin,end in [('boundary',(j-1,19),(j,0)),('within',(j,t),(j,t+1))]:
                pair_at=lambda field:(field[(i,*origin)],field[(i,*end)])
                result.append((row['file'],row['start'],j+1,clock,*pair_at(x),*pair_at(b),*pair_at(r)))
    return result


def fit(a,b):
    mu=a.mean(0)
    v=b.mean(0)
    f=a-mu
    gram=f.T@f
    w=np.linalg.solve(gram+.01*np.diag(np.maximum(np.diag(gram),1.e-12)),f.T@(b-v))
    return w,v-mu@w


def main():
    base=Bases()
    u,rows=read_cases('fit')
    for proto in ('A','B'):
        events=transitions(u,common_tape(base,'fit',proto,u,rows),rows)
        models={}
        for clock in ('boundary','within'):
            group=[q for q in events if q[3]==clock]
            for k,index in [('X',4),('R',8)]:
                models[clock+'/'+k]=fit(np.stack([q[index] for q in group]),np.stack([q[index+1] for q in group]))
        (OUT/f'reset-weights-{proto}.json').write_text(json.dumps({k:[v.tolist() for v in item] for k,item in models.items()})+'\n')
        for role in ROLES:
            uv,meta=read_cases(role)
            sample=transitions(uv,common_tape(base,role,proto,uv,meta),meta)
            entries=[]
            for f,origin,j,clock,x0,x1,b0,b1,r0,r1 in sample:
                dx,db,dr=x1-x0,b1-b0,r1-r0
                values=dict(x_step=np.mean(dx**2),b_step=np.mean(db**2),r_step=np.mean(dr**2),
                            minus2xb=-2*np.mean(dx*db),native=np.mean(r1**2))
                # Predict each true next pooled residual. x0 and r0 are both oracle histories for blind A.
                for key,(W,c) in models.items():
                    pred=r0@W+c if key.endswith('/R') else x0@W+c-b1
                    values[key]=np.mean((pred-r1)**2)
                entries.append(dict(file=f,start=origin,block=j,clock=clock,**values))
            pd.DataFrame(entries).to_csv(OUT/f'reset-{role}-{proto}.csv.gz',index=False)
            print('reset',proto,role,flush=True)

if __name__=='__main__':
    main()
