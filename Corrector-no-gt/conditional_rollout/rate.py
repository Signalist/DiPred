"""Cross-fitted observable phase-speed bias for a finite, noisy prefix."""
import json
import numpy as np
import torch
from .data import WEIGHTS,OUT,array,dataset,save
from .memory import WakeMemory,flatten,phases,wrapped,load_bank

def descriptors(mem):
    x=mem.x;z=mem.project(flatten(x)/mem.speed[:,None,None]);phi=phases(z)
    step=wrapped(phi[:,:,1:]-phi[:,:,:-1]);w=mem.w
    prior=(mem.omega*w).sum(1)
    def av(q):return (w*q).sum(1)
    r=z.norm(dim=-1)
    # Velocity at the inlet and bulk location are interpretable proxies for convection speed.
    long=x[:,0].mean((1,2,3));c0=x[:,0,:,:,:8].mean((1,2,3));c1=x[:,0,:,:,-8:].mean((1,2,3))
    u=mem.speed
    cos=phi.cos();sin=phi.sin()
    features=[prior,u,long,c0,c1,(c0-c1)/u,mem.slope_ratio,mem.misfit,
              av(step[:,:,:9].mean(2)/mem.omega),av(step[:,:,9:].mean(2)/mem.omega),
              av(r.mean(2)),av((r[:,:,-1]-r[:,:,0])),av(step.std(2)/mem.omega),
              ((mem.omega-prior[:,None]).square()*w).sum(1).sqrt()/prior]
    return torch.stack(features,1),prior

def ridge(a,y,lam):
    loc=a.mean(0); std=a.std(0).clip(1e-6);n=(a-loc)/std
    base=y.mean(0); target=y-base
    coef=np.linalg.solve(n.T@n+np.eye(n.shape[1])*lam*len(n),n.T@target)
    return loc,std,coef,base

def rate_fit():
    bank=load_bank();rows=dataset('fit');features=[];labels=[];files=[];details=[]
    for i in range(0,len(rows),4):
        part=rows[i:i+4];source=torch.cat([array(part,'x'),array(part,'y')],2)
        for s in range(0,801,80):
            x=source[:,:,s:s+20]; future=source[:,:,s+20:s+420]
            m=WakeMemory(x,bank,[r['file'] for r in part],0.)
            a,base=descriptors(m)
            z=m.project(flatten(torch.cat([x,future],2))/m.speed[:,None,None]);phi=phases(z)
            delta=wrapped(phi[:,:,1:]-phi[:,:,:-1]);running=delta[:,:,19:].cumsum(2)
            # Future angular displacement on each neighbour's plane, averaged near 80,200,400 frames.
            target=torch.stack([((running[:,:,n-20:n]/torch.arange(n-19,n+1,device=x.device)).mean(2)*m.w).sum(1)/base-1
                                  for n in (80,200,400)],1)
            features.extend(a.cpu().numpy());labels.extend(target.cpu().numpy());files.extend([r['file'] for r in part])
            details.extend(dict(file=r['file'],start=r['start']+s) for r in part)
    a,y=np.asarray(features),np.asarray(labels);ids=np.array(files)
    # Entire Re held out at both feature construction and regression validation.
    alphas=(.003,.01,.03,.1,.3,1.,3.,10.)
    pred=np.empty((len(a),len(alphas),3))
    for ni,n in enumerate(sorted(set(ids))):
        test=ids==n
        for j,l in enumerate(alphas):
            loc,scale,coef,base=ridge(a[~test],y[~test],l)
            pred[test,j]=(a[test]-loc)/scale@coef+base
    risk=(pred-y[:,None])**2
    # Average near and mid-term fractional-frequency errors using all fitting records equally.
    j=int(risk[:,:,:2].mean((0,2)).argmin())
    loc,scale,coef,base=ridge(a,y,alphas[j])
    cfg=dict(features=loc.tolist(),scale=scale.tolist(),coef=coef.tolist(),intercept=base.tolist(),ridge=alphas[j],
             cv_risk=risk.mean(0).tolist(),prior_risk=(y**2).mean(0).tolist(),grid=list(alphas))
    cfg['folds']={}
    for fid in sorted(set(ids)):
        loc,scale,coef,base=ridge(a[ids!=fid],y[ids!=fid],alphas[j])
        cfg['folds'][fid]=dict(features=loc.tolist(),scale=scale.tolist(),coef=coef.tolist(),intercept=base.tolist())
    save(WEIGHTS/'rate.json',cfg)
    np.savez_compressed(OUT/'rate_crossfit.npz',files=ids,starts=[r['start'] for r in details],
                        target=y,forecast=pred[:,j],features=a)
    print('grouped accuracy',cfg['prior_risk'],risk[:,j].mean(0),flush=True)

def predicted_rate(m,cfg):
    x,base=descriptors(m)
    def as_tensor(k):return torch.as_tensor(cfg[k],device=x.device,dtype=x.dtype)
    return (((x-as_tensor('features'))/as_tensor('scale')).clamp(-4,4)@as_tensor('coef')+as_tensor('intercept')).clamp(-.35,.35)

if __name__=='__main__':rate_fit()
