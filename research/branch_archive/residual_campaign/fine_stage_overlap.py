"""Fit-only linear diagnostic: recover signed decoder high-pass components from physical fields."""
import pandas as pd
import numpy as np
import torch
from common import load
from fit_state import load_split,probability,device
from fine_point import ROOT,fields,local_part

@torch.inference_mode()
def main():
    device()
    models={}
    results=[]
    for role in ('fit','source_selection','development','historical'):
        r=load_split(role); d=load(role)
        rows=d['rows']
        assert rows==r['rows']
        weights=probability(rows)
        covs={k:0 for k in ['centered','absolute']}
        for i in range(0,len(rows),4):
            sl=slice(i,i+4)
            p,s=fields(d['z'][sl].cuda(),r['f'][sl].cuda(),True)
            # Identical high-pass geometry as the deterministic point-head output filter.
            p,s=local_part(p),local_part(s)
            n=len(rows[sl])
            y=s.reshape(n,20,12,32,64).permute(0,1,3,4,2).reshape(n,-1,12).double()
            for k,nchan in [('centered',15),('absolute',25)]:
                x=p[:,:nchan].reshape(n,20,nchan,32,64).permute(0,1,3,4,2).reshape(n,-1,nchan).double()
                x=torch.cat((x,torch.ones_like(x[:,:,:1])),2)
                if role=='fit':
                    # Use all leads and selected spatial locations. Rotate across all 16 tile phases.
                    t=torch.arange(20,device=p.device)[None,:,None,None]
                    ky=torch.arange(32,device=p.device)[None,None,:,None]
                    kx=torch.arange(64,device=p.device)[None,None,None,:]
                    si=torch.arange(i,i+n,device=p.device)[:,None,None,None]
                    mask=(((si+t)%4==ky%4)&((si+t//4)%4==kx%4)).reshape(n,-1)
                    v=torch.cat((x[mask].reshape(n,-1,nchan+1),y[mask].reshape(n,-1,12)),2)
                    a=v.transpose(1,2)@v/v.shape[1]
                    w=torch.as_tensor(weights[sl],device=x.device)[:,None,None]
                    covs[k]=covs[k]+(a*w).sum(0)
                else:
                    e=y-x@models[k]
                    # Per-window, per-denoising-stage, per-type original physical-channel pair.
                    er=e.square().reshape(n,-1,3,2,2).mean((1,4)).cpu().numpy()
                    total=y.square().reshape(n,-1,3,2,2).mean((1,4)).cpu().numpy()
                    for rr,ee,tt in zip(rows[sl],er,total):
                        for sidx in range(3):
                            for q,key in enumerate(('prediction','channel_contrast')):
                                results.append(dict(split=role,**rr,physical_info=k,step=sidx+2,field=key,
                                    residual_power=ee[sidx,q],target_power=tt[sidx,q]))
        if role=='fit':
            for k,c in covs.items():
                n=c.shape[0]-12
                gram=c[:n,:n]
                cross=c[:n,n:]
                scale=gram.diag().clamp_min(1e-12).sqrt()
                standardized=gram/scale[:,None]/scale[None,:]
                shrink=torch.eye(n,device=c.device,dtype=c.dtype)*1e-5
                models[k]=torch.linalg.solve(standardized+shrink,cross/scale[:,None])/scale[:,None]
    d=pd.DataFrame(results)
    d.to_csv(ROOT/'fine_stage_overlap_windows.csv.gz',index=False)
    g=d.groupby(['split','physical_info','file','step','field'])[['residual_power','target_power']].mean().groupby(['split','physical_info','step','field']).mean().reset_index()
    g['explained_power']=1-g.residual_power/g.target_power
    g.to_csv(ROOT/'fine_stage_overlap_summary.csv',index=False)
if __name__=='__main__': main()
