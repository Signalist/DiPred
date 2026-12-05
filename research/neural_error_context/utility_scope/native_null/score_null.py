"""Score all leads on named, previously opened data only. The two new facilities are excluded."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from fit_null import HERE,REV,NullHead,make,bundle,src,device
from physical_metrics import rows as metrics
ALLOWED=['source_selection','sim_validation','valid','well_confirmation','well_replication','seoul','convection']

def main(roles,seeds):
    device();out=[]
    loaded={}
    for a in ['nested','plain','history']:
        for s in seeds:
            t=f'{a}_{s}_1200';m=NullHead(a).cuda().eval()
            if not (HERE/(t+'_curve.csv')).exists():raise RuntimeError('incomplete '+t)
            ck=torch.load(HERE/(t+'.pt'),map_location='cpu');m.load_state_dict(ck['weights']);loaded[t]=m
    for role in roles:
        assert role in ALLOWED,role
        q=bundle(role)
        xs,zs,ys,hs=make(role,q);records=[]
        with torch.no_grad():
            for i in range(0,len(xs),6):
                sl=slice(i,i+6);x,z,y,h=[v[sl].cuda() for v in (xs,zs,ys,hs)]
                preds={k:m(x,z,h) for k,m in loaded.items()};preds['history_base']=h
                for k,v in preds.items():
                    records+=metrics(q['rows'][sl],k,v,y,h)
        d=pd.DataFrame(records);d.to_csv(HERE/f'{role}_leads.csv.gz',index=False)
        f=d.groupby(['domain','file','arm'])[['mse','mean_field','dynamic','lag1','lag4','fluctuation','target_fluctuation','fluct_corr','energy','dot']].mean()
        for k,mask in [('first',d.lead==1),('first5',d.lead<=5),('last5',d.lead>=16)]:
            f[k]=d[mask].groupby(['domain','file','arm']).mse.mean()
        f.reset_index().assign(role=role).to_csv(HERE/f'{role}_files.csv',index=False)
        out.append(f.groupby(['domain','arm']).mean().reset_index().assign(role=role))
        print(role,len(xs),len(loaded),flush=True)
    pd.concat(out).to_csv(HERE/'absolute.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--roles',nargs='+',default=ALLOWED)
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    a=p.parse_args();main(a.roles,a.seeds)
