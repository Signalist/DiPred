"""Cross the supplied block with the corrector's forecast age at the same boundary."""
import pandas as pd
import torch
from research.temporal_residual.evaluation import origins,load_block
from .common import Native,OUT
from .score import net_for,issue,measures


@torch.inference_mode()
def main():
    native=Native()
    meta=origins("calibration")
    rows=[]
    for name in ("episode_plain","transport-mixed","spectral-shared"):
        for measured in (False,True):
            for restart in (False,True):
                net=net_for(name,"unobserved",42,native)
                for off in range(0,len(meta),8):
                    ids=meta[off:off+8]
                    h=load_block(ids,0)
                    net.reset(h)
                    for j in range(9):
                        p,_=issue(net,"unobserved",h)
                        if not torch.isfinite(p).all(): raise FloatingPointError((name,j))
                        h=p
                        if j==3:
                            if measured: h=load_block(ids,4)
                            if restart:
                                if hasattr(net,"j"): net.j=0
                                else: net.count=0
                        if j>=4:
                            f,w=measures(p,load_block(ids,j+1))
                            for m,v,u in zip(ids,f,w):
                                rows.append((name,measured,restart,m["file"],m["start"],j+1,
                                            v[...,0].mean(),u[...,0].mean(),v[...,1].mean()))
    pd.DataFrame(rows,columns="name measured restart file start block mse mean dynamic".split()).to_csv(OUT/"clock-reset.csv.gz",index=False)


if __name__=="__main__": main()
