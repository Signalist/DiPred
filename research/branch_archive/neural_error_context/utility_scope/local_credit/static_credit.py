"""Single global or four fixed lead-block weights as simpler same-geometry controls."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
from local_credit_model import HERE,LIB,undo
from prepare_credit import ROLES
from train_credit import dataset
from train_controls import weights
def fit_statics():
    fits={}
    for role in ROLES[:2]:
        d=dataset(role);f,g,a,e=d['tensors']
        frame=pd.DataFrame(d['meta']);frame['e']=e.mean(1).numpy()
        risk=frame.groupby(['domain','file']).e.mean().groupby('domain').mean()
        w=torch.from_numpy(weights(d['meta'])/frame.domain.map(risk).to_numpy()).float()
        fits[role]=[(val.reshape(len(w),4,32,*val.shape[2:]).mean(2)*w.reshape(len(w),1,*([1]*(val.ndim-2)))*.5).sum(0).double().numpy() for val in (g,a)]
    g=sum(z[0] for z in fits.values());a=sum(z[1] for z in fits.values())
    out={}
    for k,ix in LIB.items():
        gg=g[:,ix,:][:,:,ix];aa=a[:,ix]
        for n in (1,4):
            gs,vs=(gg.mean(0,keepdims=True),aa.mean(0,keepdims=True)) if n==1 else (gg,aa)
            co=[]
            for m,v in zip(gs,vs):
                scale=m.trace().clip(1e-20,None);m=m/scale;v=v/scale
                sol=minimize(lambda z:z@m@z-2*v@z,np.zeros(len(ix)),jac=lambda z:2*m@z-2*v,bounds=[(-1,1)]*len(ix),method='L-BFGS-B',options={'ftol':1e-14,'gtol':1e-10,'maxiter':500})
                assert sol.success,(k,sol.message)
                co.append(sol.x.tolist())
            out[k+('_global' if n==1 else '_four_leads')]=co
    (HERE/'static_source_weights.json').write_text(json.dumps(out,indent=2)+'\n')

def forecast(base,p,weights):
    out={}
    for name,values in weights.items():
        k=name.split('_')[0];c=p.new_tensor(values);c=c.expand(4,-1) if len(c)==1 else c
        c=c.repeat_interleave(32,0)[None,...,None]
        out[name]=base+undo((c*p[:,:,LIB[k]]).sum(2))
    return out
if __name__=='__main__':torch.set_num_threads(1);fit_statics()
