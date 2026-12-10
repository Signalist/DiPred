"""Privileged matched-rank diagnostics for auxiliary forecast errors."""
import argparse
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from evidence import HERE,VALID,Support,center_net,pack,device

def tiling(a):
    return a.reshape(len(a),2,4,5,4,8,8,8).permute(0,4,6,2,1,3,5,7).reshape(len(a),32,4,640)

def span_projection(basis,v):
    # Subtract the best local linear combination using no target entries.
    g=basis.transpose(-1,-2)@basis
    inverse=torch.linalg.pinv(g,rcond=1e-6,hermitian=True)
    return v-basis@(inverse@(basis.transpose(-1,-2)@v))

def expand(t):
    y=t.permute(0,3,4,1,2).reshape(-1,2,4)
    y=F.interpolate(y,size=20,mode='linear',align_corners=True)
    return y.reshape(len(t),32,64,2,20).permute(0,3,4,1,2)

def normalized(v,units):
    return v*(units/v.square().mean(-2,keepdim=True).clamp_min(1e-18).sqrt())

@torch.no_grad()
def stats(o,fields,future,base,eng,ordinary):
    err=[]
    for origin in (8,12,16):
        past=o[:,:,:origin].contiguous()
        _, alternatives=eng.forecasts(past)
        observed=o[:,:,None,origin:origin+4]
        err.append(observed-alternatives)
    support=torch.stack(err,3).mean(3)
    motion=o[:,:,-4:]-o[:,:,-8:-4]
    raised=torch.stack([expand(a) for a in support.unbind(2)],2)
    no_sign=torch.stack([expand(a.abs()) for a in support.unbind(2)],2)
    moved=raised.roll((8,16),(-2,-1))
    other=torch.stack([expand(motion),expand(motion.roll(1,2)-motion)],2)
    generic=torch.stack((ordinary(o,fields)-base,(fields[:,:,5]-fields[:,:,2]).roll(1,2)),2)
    keys=('signed_support','magnitude','shifted','observed_motion','native')
    models=dict(zip(keys,(raised,no_sign,moved,other,generic)))
    base_span=torch.stack([tiling(f).double() for f in (fields[:,:,4]-fields[:,:,3],fields[:,:,5]-fields[:,:,2],
                              fields[:,:,6]-fields[:,:,1],fields[:,:,0]-base,fields[:,:,2]-base)],-1)
    # Rescale directional pairs from the observation alone before bounded optimization.
    units=tiling(o-o.mean(2,True)).double().square().mean(-1,keepdim=True).clamp_min(1e-14).sqrt()[...,None]
    y=tiling(future-base).double()
    cost=y.square().mean((1,2,3))
    out=[]
    for name,fields in models.items():
        raw=torch.stack([tiling(q).double() for q in fields.unbind(2)],-1)
        for label,v0 in [('full',raw),('extra',span_projection(base_span,raw))]:
            energy=v0.square().mean(-2)
            v=normalized(v0,units)
            vv=v.transpose(-1,-2)@v
            vty=(v*y[...,None]).sum(-2)
            alpha=(vty/vv.diagonal(dim1=-1,dim2=-2).clamp_min(1e-14)).clamp(-1,1)
            per=((2*alpha*vty-alpha.square()*vv.diagonal(dim1=-1,dim2=-2))/640).mean((1,2))
            coef=torch.linalg.pinv(vv,rcond=1e-6,hermitian=True)@vty[...,None]
            joint=(coef[...,0]*vty).sum(-1).mean((1,2))/640
            v=torch.stack((cost,per[:,0],per[:,1],joint,energy.mean((1,2,3))),1)
            out.append((name,label,v.cpu().tolist()))
    return out

def run(roles):
    device()
    eng=Support()
    other=center_net('signed')
    records=[]
    for r in roles:
        data,meta=pack(r)
        x,z,y,_,_,_,h=data
        for i in range(0,len(meta),6):
            j=slice(i,i+6)
            for name,space,risk in stats(*[a[j].cuda() for a in (x,z,y,h)],eng,other):
                for row,values in zip(meta[j],risk):
                    records.append(dict(row,role=r,mode=name,projection=space,**dict(zip(('base_mse','bound1','bound2','two_direction_oracle','direction_energy'),values))))
        print(r,len(meta),flush=True)
    d=pd.DataFrame(records)
    d.to_csv(HERE/'span_windows.csv.gz',index=False)
    cols=['base_mse','bound1','bound2','two_direction_oracle','direction_energy']
    labels=['role','domain','projection','mode']
    f=d.groupby(labels+['file'])[cols].mean()
    g=f.groupby(level=labels).mean()
    for name in ('bound1','bound2','two_direction_oracle'):
        g[name+'_gain']=100*g[name]/g.base_mse
    g.to_csv(HERE/'span_domains.csv')
    a=[]
    for ident,part in f.groupby(level=labels[:3]):
        m=part.reset_index().pivot(index='file',columns='mode',values=cols)
        ix=np.random.default_rng(183).integers(0,len(m),(4000,len(m)))
        x=m['base_mse'].signed_support.to_numpy()
        for metric in ('bound1','bound2','two_direction_oracle'):
            p=m[metric]
            truth=p.signed_support.to_numpy()
            for control in ('magnitude','shifted','observed_motion','native'):
                v=truth-p[control].to_numpy()
                expr=100*v[ix].mean(1)/x[ix].mean(1)
                lo,hi=np.quantile(expr,[.025,.975])
                a.append(dict(zip(labels[:3],ident),metric=metric,ref=control,gain_pp=100*v.mean()/x.mean(),low=lo,high=hi))
    pd.DataFrame(a).to_csv(HERE/'span_pairs.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--roles',nargs='+',choices=VALID,default=VALID)
    a=p.parse_args()
    run(a.roles)
