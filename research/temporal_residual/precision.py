"""Quantify complex GEMM batch-shape sensitivity against double accumulation."""
import pandas as pd
import torch
from reliability.backbone import configure
from .conditional import inputs,invert
from .data import correction,panel,OUT
from .evaluation import Forecast


@torch.no_grad()
def main():
    configure()
    h,b,y,meta=panel("calibration")
    model=Forecast("conditioned",42,None)
    w=model.head.w[model.head.group];rows=[]
    for j in range(0,len(h),8):
        x,p,t=h[j:j+8],b[j:j+8],y[j:j+8]
        d=correction(model.simple,x,p)
        a=inputs(x,p,d,"conditioned")
        ref=p+d+invert((a.cdouble()@w.cdouble()).cfloat(),p)
        batch=p+d+model.head(x,p,d)
        alone=torch.cat([model.issue(z,k)[0] for z,k in zip(x.split(1),p.split(1))])
        for mode,f in (("batch8",batch),("batch1",alone),("complex128_product",ref)):
            for k,m in enumerate(meta[j:j+8]):
                rows.append(dict(file=m["file"],start=m["start"],mode=mode,mse=float((t[k]-f[k]).square().mean()),
                                 max_difference=float((f[k]-ref[k]).abs().max()),rms=float((f[k]-ref[k]).square().mean().sqrt())))
    pd.DataFrame(rows).to_csv(OUT/"precision.csv",index=False)


if __name__=="__main__": main()
