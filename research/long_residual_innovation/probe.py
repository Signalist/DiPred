"""Offline per-patch projection and whole-trajectory cross-fitted readout of legal dynamic fields."""
import numpy as np
import pandas as pd
import torch
from .core import *
from .data import measured

def measure(e,h0,h,b,f,p,y):
    # Four independent row bands by two column bands, for each velocity separately.
    def patch(v):
        n,c,t,height,width=v.shape
        return v.reshape(n,c,t,4,height//4,2,width//2).permute(0,1,3,5,2,4,6).reshape(n*c*8,-1)
    trend=torch.linspace(-1,1,20,device=h.device).view(1,1,20,1,1)
    fields=[center(f),center(b-f),center(h),center(h0),trend*(h[:,:,-1:]-h.mean(2,keepdim=True)),
            trend*(h0[:,:,-1:]-h0.mean(2,keepdim=True)),center(p-f)]
    x=torch.stack([patch(v) for v in fields],1)
    r=patch(center(y-p))
    gram=x@x.transpose(1,2)/r.shape[-1]
    dot=(x*r[:,None]).mean(-1)
    ener=r.square().mean(-1)
    return [a.cpu().numpy() for a in (gram,dot,ener)]

def solve(g,d):
    scale=np.trace(g,axis1=-2,axis2=-1)/g.shape[-1]
    return np.linalg.solve(g+np.eye(g.shape[-1])*(.001*scale[...,None,None]+1e-12),d[...,None])[...,0]

@torch.no_grad()
def main(method):
    configure();e=Engine(42);net=load_net_fit(method,42) if method in ('free','split','free_fresh','split_fresh','corr_refit','strong_free','strong_split') else None
    G=[];D=[];E=[];meta=[]
    for role in ('fit','selection','locked12'):
        if role=='locked12' and not (OUT/'study-lock.json').exists():continue
        H,Y,rows=measured(role,200)
        for s in range(0,len(H),6):
            x=H[s:s+6].cuda();t=Y[s:s+6].cuda()
            for j,(h,b,f,m,p) in enumerate(e.issue(x,10,method,net)):
                g,d,v=measure(e,x,h,b,f,p,t[:,j])
                G.extend(g);D.extend(d);E.extend(v)
                meta.extend((role,r['file'],r['start'],j+1,c,a) for r in rows[s:s+6] for c in ('u','v') for a in range(8))
    cols=['role','file','start','block','channel','patch']
    df=pd.DataFrame(meta,columns=cols)
    G=np.array(G,dtype='d');D=np.array(D,dtype='d');E=np.array(E,dtype='d')
    files=sorted(df[df.role=='fit'].file.unique())
    folds={f:i%5 for i,f in enumerate(np.random.default_rng(737).permutation(files))}
    df['fold']=df.file.map(folds).fillna(-1).astype(int)
    w=solve(G,D)
    gains=lambda ix,coef:(2*(D[ix]*coef).sum(1),np.einsum('ni,nij,nj->n',coef,G[ix],coef))
    df['oracle_A'],df['oracle_Q']=gains(np.arange(len(df)),w)
    df['base']=E
    for _,part in df.groupby(['block','channel','patch']):
        for fit,te,tag in [(part.role=='fit',part.role=='fit','insample'),(part.role=='fit',part.role!='fit','legal')]+[
            ((part.role=='fit')&(part.fold!=fold),part.fold==fold,'legal') for fold in range(5)]:
            ix=part.index[fit];ti=part.index[te]
            if len(ti)==0:continue
            coef=np.broadcast_to(solve(G[ix].mean(0),D[ix].mean(0)),(len(ti),len(D[0])))
            df.loc[ti,tag+'_A'],df.loc[ti,tag+'_Q']=gains(ti,coef)
    df.to_csv(OUT/f'probe-{method}.csv.gz',index=False,float_format='%.9g')
    fields=['base','oracle_A','oracle_Q','legal_A','legal_Q','insample_A','insample_Q']
    agg=df.groupby(['role','file'])[fields].mean().groupby(level=0).mean()
    for key in ['oracle','legal','insample']:agg[key+'_gain']=100*(agg[key+'_A']-agg[key+'_Q'])/agg.base
    agg.to_csv(OUT/f'probe-summary-{method}.csv')
    print(method,agg.filter(like='gain').round(3).to_string(),flush=True)
if __name__=='__main__':
    import sys
    main(sys.argv[1])
