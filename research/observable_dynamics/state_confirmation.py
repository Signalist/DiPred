"""Locked external test of residual refresh intervals and the residual left by the shared correction."""
import sys
import pandas as pd
import torch
from .common import OUT,WEIGHTS,Native,Forecast,panel,read,oracle_basis,project,power
from .transition import observable,state
from .score import reserve_block,issue,net_for
from .freeze import verify


@torch.inference_mode()
def run(role):
    verify()
    weights=torch.load(WEIGHTS/"state-transition.pt",map_location="cuda")
    native=Native()
    simple=Forecast("simple",42,native)
    shared=net_for("spectral-shared","short",42,native)
    if role in ("reserve","gap"): meta=read(OUT/f"{role}-source.json")
    else: hist,base,truth,meta=panel(role)
    rows=[];bounds=[]
    for i in range(0,len(meta),8):
        ids=meta[i:i+8]
        if role in ("reserve","gap"):
            h=reserve_block(ids,0);b=native(h);y=reserve_block(ids,1)
        else: h,b,y=hist[i:i+8],base[i:i+8],truth[i:i+8]
        s,_=simple.issue(h,b)
        shared.reset(h)
        new,_=issue(shared,"short",h,b)
        e=y-s;u=observable(h,b,s)
        for name,res in (("simple",e),("shared",y-new)):
            for k in (4,12):
                after=res-project(res,oracle_basis(h,k))
                for m,mse,base_mse in zip(ids,power(after).tolist(),power(res).tolist()):
                    bounds.append((m["file"],m["start"],name,k,mse,base_mse))
        for kind in ("pixel","stencil"):
            for interval in (0,1,2,4,8,20):
                p=(u[:,:,0].movedim(1,-1)@weights["init"]).movedim(-1,1)
                for j in range(1,20):
                    if interval and (j-1)%interval==0: p=e[:,:,j-1]
                    a=torch.cat([u[:,:,j],state(p,kind)],1)
                    p=(a.movedim(1,-1)@weights[kind]).movedim(-1,1)
                    for m,mse,v in zip(ids,power(p-e[:,:,j]).tolist(),power(e[:,:,j]).tolist()):
                        rows.append((m["file"],m["start"],kind,interval,j+1,mse,v))
    pd.DataFrame(rows,columns="file start kind interval lead mse base".split()).to_csv(OUT/f"held-state-{role}.csv.gz",index=False)
    pd.DataFrame(bounds,columns="file start name rank mse base".split()).to_csv(OUT/f"held-span-{role}.csv.gz",index=False)


if __name__=="__main__":
    for role in sys.argv[1:]: run(role)
