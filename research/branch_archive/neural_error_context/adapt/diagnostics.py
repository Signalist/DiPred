"""Opportunity and identifiability using original source, oracle columns always diagnostic."""
import numpy as np
import pandas as pd
import torch
from adapt_train import prepare,get,ROOT
from adapt_model import simple
from fit_state import device
@torch.inference_mode()
def main():
    device()
    out=[]
    for role in ('fit','source_selection'):
        raw=prepare(role)
        for view in ('nom','stress'):
            for i in range(0,len(raw['rows']),8):
                sl=slice(i,i+8);m,s,d,h,emp,eh,ev,v,b=get(raw,sl,view);y=raw['y'][sl]
                ms=lambda x:x.square().mean((1,2,3,4))
                a,gate=simple(get(raw,sl,view))
                diff=h-v;target=y-v
                tm=diff.mean(2,keepdim=True);dt=diff-tm
                along=lambda g: ((target*g).mean((1,2,3,4))/ms(g).clamp_min(1e-18))[:,None,None,None,None]
                glob=v+along(diff).clamp(0,1)*diff
                separated=v+along(tm)*tm+along(dt)*dt
                fshape=v+along(tm).clamp(0,1)*tm+along(dt).clamp(0,1)*dt
                stats=dict(v=ms(y-v),h=ms(y-h),empirical=ms(y-emp),simple=ms(y-a),whole_oracle=ms(y-glob),mean_dyn_oracle=ms(y-separated),mean_dyn_convex=ms(y-fshape),
                    delta=ms(diff),h_advantage=ms(y-v)-ms(y-h),lambda_h=along(diff).flatten(),h_risk=eh[:,:,0].square().mean((1,2,3,4)),v_risk=ev[:,:,0].square().mean((1,2,3,4)),
                    h_adapt=(eh[:,:,0]+eh[:,:,1]).square().mean((1,2,3,4)),v_adapt=(ev[:,:,0]+ev[:,:,1]).square().mean((1,2,3,4)))
                for j,r in enumerate(raw['rows'][sl]):out.append(dict(role=role,view=view,**r,**{k:float(q[j]) for k,q in stats.items()}))
    raw=pd.DataFrame(out);raw.to_csv(ROOT/'opportunity_windows.csv.gz',index=False)
    cols=list(stats)
    files=raw.groupby(['role','view','file'])[cols].mean().reset_index()
    print((files.groupby(['role','view'])[['v','h','empirical','simple','whole_oracle','mean_dyn_oracle','mean_dyn_convex']].mean()*1e6).to_string())
    print(files.groupby(['role','view']).apply(lambda g:g.h_advantage.corr(g.v_adapt-g.h_adapt,method='spearman')).to_string())
if __name__=='__main__':main()
