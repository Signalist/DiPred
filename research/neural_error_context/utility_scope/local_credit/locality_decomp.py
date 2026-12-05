"""Separate changing the projection span from changing only the oracle coefficient scope."""
import argparse
import pandas as pd
import torch
from local_credit_model import HERE,Library,LIB,tiles,perpendicular
from prepare_credit import stream,oracle,ROLES,DEV
from fit_state import device
@torch.inference_mode()
def run(roles):
    model=Library();rows=[]
    for role in roles:
        for obs,meta in stream(role):
            x,b,v=[obs[k].cuda() for k in ('x','b','v')]
            base,raw=model(x,b,v)
            glob=perpendicular(tiles(raw,'window'))[:,0].reshape_as(raw)
            for group in ('window','five','local'):
                e=tiles((obs['y'].cuda()-base)[:,None],group)
                fixed=tiles(glob,group)
                local=perpendicular(tiles(raw,group))
                for name,p in [('window',fixed),(group,local)] if group!='window' else [('window',fixed)]:
                    err,_,_,vals=oracle(e,p)
                    data={'base':err.mean(1)}
                    for k,(un,bo) in vals.items():
                        data[k+'_upper']=un
                        if bo is not None:data[k+'_bounded']=bo
                    data['native1_energy']=p[:,:,4].square().mean((1,2))
                    data['extra1_energy']=p[:,:,8].square().mean((1,2))
                    cols=list(data);a=torch.stack([data[k] for k in cols],1).cpu().numpy()
                    for r,z in zip(meta,a):rows.append(dict(**r,role=role,projection_scope=name,coefficient_scope=group,**dict(zip(cols,z))))
    d=pd.DataFrame(rows);d.to_csv(HERE/'locality_windows.csv.gz',index=False)
    met=cols;out=d.groupby(['role','domain','projection_scope','coefficient_scope','file'])[met].mean().groupby(['role','domain','projection_scope','coefficient_scope']).mean()
    for k in met:
        if k!='base':out[k+'_pct']=100*out[k]/out.base
    out.to_csv(HERE/'locality_domains.csv')
if __name__=='__main__':
    device();torch.set_num_threads(1);run([*ROLES[2:],*DEV])
