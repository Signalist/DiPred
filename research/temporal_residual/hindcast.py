"""Probe a genuinely observed residual inside the available 20-frame history."""
import sys

import pandas as pd
import torch
from reliability.backbone import configure
from .conditional import Conditional,invert
from .data import OUT,Native,correction,panel,simple
from .screen import MODELS
from .spectral import coefficient,design,frequencies,partition,transform


def shifted(native,h):
    # Only the first ten measurements are available to the shifted native issue.
    h10=h[:,:,:10]
    padded=torch.cat([h10[:,:,:1].expand(-1,-1,10,-1,-1),h10],dim=2)
    return native(padded.contiguous())


def inputs(kind,h,b,d,other):
    a=design(h,b,d)
    valid=h[:,:,10:]-other[:,:,:10]
    overlap=other[:,:,10:]-b[:,:,:10]
    if kind=="refit": return a
    if kind=="defect": cols=[valid]
    elif kind=="overlap": cols=[overlap]
    elif kind=="both": cols=[valid,overlap]
    else: raise ValueError(kind)
    return torch.cat([a]+[transform(z) for z in cols],2)


class Hindcast:
    def __init__(self,ck,seed,native):
        self.native=native if native is not None else Native()
        self.prior=Conditional(torch.load(MODELS/f"conditioned-{seed}.pt",map_location="cpu"))
        self.kind=ck["kind"]
        self.w=ck["w"].cuda()[partition("shell","cuda")]

    def __call__(self,h,b,d):
        o=shifted(self.native,h)
        return self.prior(h,b,d)+invert(inputs(self.kind,h,b,d,o)@self.w,b)


@torch.no_grad()
def run(seed):
    spec=simple(seed);native=Native()
    prior=Conditional(torch.load(MODELS/f"conditioned-{seed}.pt",map_location="cpu"))
    groups=partition("shell","cuda");mul=1+(~frequencies("cuda")[3]).double()
    kinds=("refit","defect","overlap","both")
    grams={k:[None]*4 for k in kinds};models={};rows=[]
    for role in ("fit","calibration"):
        h,b,y,meta=panel(role)
        for j in range(0,len(h),12):
            x,p,t=h[j:j+12],b[j:j+12],y[j:j+12]
            d=correction(spec,x,p)
            pred=p+d+prior(x,p,d)
            other=shifted(native,x)
            for kind in kinds:
                a=inputs(kind,x,p,d,other)
                if role=="fit":
                    z=torch.cat([a,transform(t-pred)],2)
                    for g in range(4):
                        mask=groups==g
                        v=(z[mask].cdouble()*mul[mask,None,None].sqrt()).flatten(0,1)
                        if grams[kind][g] is None: grams[kind][g]=v.mH@v
                        else: grams[kind][g].addmm_(v.mH,v)
                else:
                    out=pred+invert(a@models[kind],p)
                    err=(t-out).square().mean((1,2,3,4)).tolist()
                    for m,e in zip(meta[j:j+12],err):
                        rows.append(dict(kind=kind,file=m["file"],start=m["start"],mse=e))
        if role=="fit":
            for kind in kinds:
                gram=torch.stack(grams[kind])
                w=coefficient(gram[:,:-40,:-40],gram[:,:-40,-40:],None,.02,0,"predictable").cfloat()
                torch.save(dict(kind=kind,w=w.cpu()),MODELS/f"hind_{kind}-{seed}.pt")
                models[kind]=w[groups]
    table=pd.DataFrame(rows)
    table.to_csv(OUT/f"hindcast-{seed}.csv",index=False)
    print(seed,table.groupby("kind").mse.mean().to_dict(),flush=True)


if __name__=="__main__":
    configure()
    for seed in map(int,sys.argv[1:]): run(seed)
