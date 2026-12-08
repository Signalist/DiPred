"""Separate readout capacity, exposure to self-generated states and revealed memory."""
import sys

import pandas as pd
import torch
from reliability.backbone import configure
from .data import OUT,Native
from .episode import features,fit_step,reference,step,training_fields
from .evaluation import Forecast
from .screen import MODELS
from .spectral import coefficient,frequencies,partition,transform


@torch.no_grad()
def run(seed,raw):
    blocks=[a.contiguous() for a in raw.split(20,2)]
    native=Native();group=partition("shell","cuda")
    net=Forecast("simple",seed,native);x0=blocks[0];rows=[]
    measured=[reference(net,h) for h in blocks[:-1]]
    for protocol in ("unobserved","lttta"):
        h=x0;ww=[];prev=torch.zeros_like(x0)
        for j,y in enumerate(blocks[1:]):
            s,_=measured[j] if j==0 or protocol=="lttta" else reference(net,h)
            if j==0: p=s
            else:
                w=fit_step("current",x0,h,s,prev,y,group)
                ww.append(w.cpu())
                p=torch.cat([step(w[group],"current",x,hx,ss,pv) for x,hx,ss,pv in
                             zip(*(v.split(8) for v in (x0,h,s,prev)))])
            rows.append(dict(kind="plain",protocol=protocol,block=j+1,mse=float((p-y).square().mean())))
            h=p if protocol=="unobserved" else y
        torch.save(ww,MODELS/f"episode-{protocol}-plain-{seed}.pt")
    # Truth-refreshed histories have the same distribution at all warm issues.
    net=Forecast("conditioned",seed,native)
    source=[reference(net,h)[0] for h in blocks[:-1]]
    mul=1+(~frequencies("cuda")[3]).double()
    for kind in ("current","prior","prior_mean","prior_scrambled"):
        sums=[None]*4
        rng=torch.Generator().manual_seed(2109)
        for j in range(1,9):
            h,s,y=blocks[j],source[j],blocks[j+1]
            prev=h-source[j-1]
            if kind=="prior_scrambled":
                # Independent retraining permutation for each window; the deployed control uses intact order.
                perm=torch.rand(len(h),20,generator=rng).argsort(1).cuda()
                prev=prev.gather(2,perm[:,None,:,None,None].expand_as(prev))
            for ids in torch.arange(len(h)).split(12):
                a=features(kind,x0[ids],h[ids],s[ids],prev[ids])
                z=torch.cat([a,transform(y[ids]-s[ids])],2)
                for g in range(4):
                    mask=group==g
                    v=(z[mask].cdouble()*mul[mask,None,None].sqrt()).flatten(0,1)
                    if sums[g] is None: sums[g]=v.mH@v
                    else: sums[g].addmm_(v.mH,v)
        gram=torch.stack(sums)
        w=coefficient(gram[:,:-40,:-40],gram[:,:-40,-40:],None,.05,0,"predictable")
        torch.save([w.cfloat().cpu()],MODELS/f"episode-lttta-pooled_{kind}-{seed}.pt")
    pd.DataFrame(rows).to_csv(OUT/f"plain-fit-{seed}.csv",index=False)
    print(seed,flush=True)


if __name__=="__main__":
    configure();fields=training_fields()
    for seed in map(int,sys.argv[1:]): run(seed,fields)
