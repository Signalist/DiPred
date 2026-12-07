"""Orthonormal grid-frequency projections and source-only common-band selection."""

from functools import lru_cache
from math import pi

import numpy as np
import pandas as pd
import torch

CUTOFFS=((4,8),(8,16),(12,24),(16,32),(32,64))
RETAIN=.75


@lru_cache(maxsize=16)
def dct_matrix(n,device,dtype):
    i=torch.arange(n,device=device,dtype=torch.float64)
    result=((i[None,:]+.5)*i[:,None]*(pi/n)).cos()*(2/n)**.5
    result[0]=1/n**.5
    return result.to(dtype)


def coefficients(value):
    m,n=value.shape[-2:]
    h,w=(dct_matrix(size,value.device,value.dtype) for size in (m,n))
    return h@value@w.T


def lowpass(value,cutoff):
    h,w=value.shape[-2:]
    a,b=cutoff
    hmat=dct_matrix(h,value.device,value.dtype)[:a]
    wmat=dct_matrix(w,value.device,value.dtype)[:b]
    return hmat.T@(hmat@value@wmat.T)@wmat


def source_summary(part,tag,fold):
    observed=part["x"]
    rows=part["rows"]
    registered=rows[["file","group","boundary","rate"]].to_dict("records")
    axes=coefficients(observed.diff(dim=2)).square().mean((1,2))
    total=axes.sum((1,2))
    assert (total>0).all()
    out=[]
    for h,w in CUTOFFS:
        ratio=axes[:,:h,:w].sum((1,2))/total
        rms=total.sqrt()/(32*64)**.5
        out.extend(dict(scope=tag,fold=fold,band_height=h,band_width=w,retained=value,increment_rms=rms_value,**key)
                   for key,value,rms_value in zip(registered,ratio.tolist(),rms.tolist()))
    return pd.DataFrame(out)


def choose(measure):
    levels=measure.groupby(["band_height","band_width","scope","rate","file"]).retained.mean().groupby(
        level=["band_height","band_width","scope","rate"],
    ).mean()
    threshold=levels.groupby(level=["band_height","band_width"]).min()
    chosen=next((c for c in CUTOFFS if threshold.loc[c]>=RETAIN),None)
    assert chosen is not None
    report=levels.reset_index()
    report["selected"]=[tuple(v)==chosen for v in report[["band_height","band_width"]].to_numpy()]
    return chosen,report


def overlap(data):
    records=[]
    q=data[data.band_height.eq(32)]
    equal=q.groupby(["scope","rate","file"]).increment_rms.mean().reset_index()
    for rate,part in equal.groupby("rate"):
        limits={k:np.quantile(v.increment_rms,[.10,.90]) for k,v in part.groupby("scope")}
        lo=max(m[0] for m in limits.values())
        hi=min(m[1] for m in limits.values())
        for source,p in part.groupby("scope"):
            records.append(dict(rate=rate,scope=source,lower_common=lo,upper_common=hi,
                                matching_fraction=float(p.increment_rms.between(lo,hi).mean()),
                                median=float(p.increment_rms.median()),originals=len(p)))
    return pd.DataFrame(records)
