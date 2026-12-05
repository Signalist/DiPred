"""Identify the actual space contributed by the current backbone after conditioning on history forecasts."""
import json
import argparse
import torch
import pandas as pd
from dataset_v5 import iterdata,Reference,ROOT
from spectral_history import SpectralHistory
from spectral_state import features,risk_logits
from transport_stencil import blocks,field

def geometry(hist,x,q):
    hv=features(x);h=hist.hist.from_features(hv)
    _,sd,m,c,r=hv
    e=m+sd[:,:,None]*(risk_logits(r).softmax(2)*c).sum(2)
    s=hist.from_prior(x,h,e)
    library=m[:,:,None]+sd[:,:,None,None]*c
    known=[h-s,e-s,*[a-s for a in library.unbind(2)]]
    d=torch.stack([blocks(v) for v in known],-2)
    qd=blocks(q-s)
    # Projection over the two-component 8x8 patch at this lead. Double precision and a fixed singular-value tolerance.
    normalized=d.double()/d.double().square().mean(-1,keepdim=True).clamp_min(1e-18).sqrt()
    cov=normalized@normalized.transpose(-1,-2)/normalized.shape[-1]
    vals,vecs=torch.linalg.eigh(cov)
    inv=torch.where(vals>vals[...,-1:]*1e-6,1/vals.clamp_min(1e-16),torch.zeros_like(vals))
    rhs=(normalized*qd.double().unsqueeze(-2)).mean(-1)
    coeff=(vecs@(inv[...,None]*(vecs.transpose(-2,-1)@rhs[...,None]))).squeeze(-1)
    par=(coeff[...,None]*normalized).sum(-2).float();n=qd-par
    return h,e,s,d,qd,par,n

@torch.inference_mode()
def run(role):
    from fit_state import device
    device();hist=SpectralHistory();ref=Reference();receipt=[]
    for raw,meta in iterdata(role):
        x,b,v,y=[raw[k].cuda() for k in ('x','b','v','y')];q=ref(x,b,v)
        h,e,s,d,qd,par,n=geometry(hist,x,q);err=blocks(y-s)
        for name,a in [('raw',qd),('parallel',par),('novel',n)]:
            dot=(a*err).mean(-1);energy=a.square().mean(-1);winloss=err.square().mean((1,2,3,4))
            def oracle(dot,energy):return 2*(dot/energy.clamp_min(1e-18)).clamp(0,1)*dot-(dot/energy.clamp_min(1e-18)).clamp(0,1).square()*energy
            sg=dot.flatten(1).mean(1);eg=energy.flatten(1).mean(1)
            for i,row in enumerate(meta):
                receipt.append(dict(**row,arm=name,base=float(winloss[i]),q=float((q[i]-y[i]).square().mean()),empirical=float((e[i]-y[i]).square().mean()),alignment=float(sg[i]),energy=float(eg[i]),signed_projection_gain=float((dot[i].square()/energy[i].clamp_min(1e-18)).mean()),positive_local_oracle_gain=float(oracle(dot[i],energy[i]).mean()),positive_global_oracle_gain=float(oracle(sg[i],eg[i])),orth_fraction=float(n[i].square().mean()/qd[i].square().mean().clamp_min(1e-16))))
    df=pd.DataFrame(receipt);df.to_csv(ROOT/f'innovation_{role}_windows.csv',index=False)
    f=df.groupby(['domain','file','arm'])[['base','q','empirical','alignment','energy','signed_projection_gain','positive_local_oracle_gain','positive_global_oracle_gain','orth_fraction']].mean().groupby(['domain','arm']).mean()
    f.to_csv(ROOT/f'innovation_{role}_opportunity.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+')
    for ph in p.parse_args().roles:run(ph)
