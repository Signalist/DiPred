"""Source-only ridge fits, rank tests and equal-budget closed-loop data collection."""
import sys
import time
import pandas as pd
import torch
from research.temporal_residual.episode import training_fields
from .common import Native, Forecast, OUT, WEIGHTS, panel, power
from .operator import Moments, design, decode, device_ck


def save(name,seed,arm,m):
    ck=m.solve()
    ck["arm"]=arm
    torch.save(ck,WEIGHTS/f"{name}-{seed}.pt")
    return device_ck(ck)


@torch.inference_mode()
def train(seed):
    tic=time.perf_counter()
    simple=Forecast("simple",seed,Native())
    arms=("ordinary","transport")
    grams={a:Moments() for a in arms}
    h,b,y,_=panel("fit")
    for x,base,t in zip(h.split(8),b.split(8),y.split(8)):
        s,_=simple.issue(x,base)
        for a in arms:
            grams[a].add(design(a,x,base,s,x,torch.zeros_like(x),0),t-s)
    short={a:save(a+"-short",seed,a,grams[a]) for a in arms}
    rows=[]
    for role in ("validation","calibration"):
        h,b,y,meta=panel(role)
        for i in range(0,len(h),8):
            x,base,t=h[i:i+8],b[i:i+8],y[i:i+8]
            s,_=simple.issue(x,base)
            for a in arms:
                phi=design(a,x,base,s,x,torch.zeros_like(x),0)
                for mode,rank in [(None,None)]+[(q,k) for q in ("energy","predictable") for k in (1,4,12)]:
                    add=decode(phi,short[a],mode,rank)
                    e=t-s
                    if rank:
                        v=short[a][mode][:,:rank]
                        z=e.flatten(1,2).movedim(1,-1)
                        oracle=((z@v)@v.T).movedim(-1,1).reshape_as(e)
                    else: oracle=e
                    for j,ic in enumerate(meta[i:i+8]):
                        rows.append(dict(role=role,file=ic["file"],start=ic["start"],arm=a,
                          basis=mode or "full",rank=rank or 40,base=float(power(e)[j]),
                          mse=float(power(e-add)[j]),oracle=float(power(e-oracle)[j])))
    pd.DataFrame(rows).to_csv(OUT/f"ranks-{seed}.csv.gz",index=False)
    short_seconds=time.perf_counter()-tic
    # Two dispersed starting positions in every fit trajectory. Both policies use identical labels.
    data=training_fields().unflatten(0,(-1,5))[:,[1,3]].flatten(0,1)
    times=[]
    for a,dist in [("transport","mixed"),("transport","teacher"),("ordinary","mixed")]:
        ck=short[a]
        for epoch in range(2):
            tic=time.perf_counter()
            m=Moments()
            # Short examples keep equal fit weight across policies and rounds.
            m.gram=grams[a].gram.clone()
            count=0
            for batch in data.split(8):
                x0=batch[:,:,:20].contiguous()
                for proto in ("unobserved","lttta"):
                    h=x0
                    prev=torch.zeros_like(h)
                    for j in range(9):
                        s,b=simple.issue(h.contiguous())
                        x=design(a,h,b,s,x0,prev,float(j>0 and proto=="unobserved"))
                        p=s+decode(x,ck)
                        target=batch[:,:,20*(j+1):20*(j+2)]
                        m.add(x,target-s)
                        if proto=="lttta": prev=target-s
                        h=target if dist=="teacher" or proto=="lttta" else p
                        count+=len(x)
            ck=save(f"{a}-{dist}",seed,a,m)
            torch.cuda.synchronize()
            times.append(dict(arm=a,distribution=dist,round=epoch+1,examples=count,
                              seconds=time.perf_counter()-tic,short_seconds=short_seconds))
            print(seed,a,dist,epoch,times[-1]["seconds"],flush=True)
            pd.DataFrame(times).to_csv(OUT/f"training-{seed}.csv",index=False)


if __name__=="__main__":
    for seed in map(int,sys.argv[1:]): train(seed)
