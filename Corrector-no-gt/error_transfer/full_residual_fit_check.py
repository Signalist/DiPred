"""Can the trained full-field architecture fit two fixed source episodes on its own histories?"""
import json

import numpy as np
import pandas as pd
import torch

from .data import ROOT,Episodes
from .full_residual import Forecast,draw
from wake_audit.evaluate import configure


def run():
    configure("cuda")
    torch.manual_seed(82)
    ds=Episodes("dipred","fit")
    available={}
    for r in sorted(ds.rows,key=lambda r:r["file"]):
        if r["frames"]>=620:
            available.setdefault(r["re"],r)
    keys=sorted(available)
    rows=[dict(available[k],start=0) for k in (keys[1],keys[-2])]
    same=ds.load(rows,200)
    other=ds.load([dict(r,start=400) for r in rows],200)
    model=Forecast(64,"independent","direct",42)
    opt=torch.optim.AdamW(model.net.parameters(),lr=.0006,weight_decay=.0001)
    rng=np.random.default_rng(82)
    out=[]
    def check(step):
        for label,s in (("fit_origins",same),("new_origins_same_files",other)):
            with torch.no_grad():
                pred=model(s[:,:,:20].contiguous(),200)
                for i,r in enumerate(rows):
                    err=pred[i,:,20:]-s[i,:,40:]
                    dc=err.reshape(2,9,20,32,64).mean(2).square().mean()
                    out.append(dict(step=step,cohort=label,file=r["file"],condition=r["re"],
                                    mse=float(err.square().mean()),dc=float(dc),within=float(err.square().mean()-dc)))
    check(0)
    x=same[:,:,:20].contiguous()
    for step in range(1,241):
        j=int(rng.integers(0,9))
        h=x
        ctx=model.net.prepare(x)
        with torch.no_grad():
            for t in range(0,20*j,20):
                b=draw(model.base,h)
                a,c=model.net(ctx,h,b,t)
                h=(b+a+c).contiguous()
        loss=0
        for w in range(j,j+2):
            b=draw(model.base,h)
            a,c=model.net(ctx,h,b,w*20)
            h=(b+a+c).contiguous()
            loss+=(h-same[:,:,20+w*20:40+w*20]).square().mean()
        opt.zero_grad(set_to_none=True)
        (loss/(2*.02**2)).backward()
        torch.nn.utils.clip_grad_norm_(model.net.parameters(),2.)
        opt.step()
        if step%80==0:check(step)
    d=pd.DataFrame(out)
    d.to_csv(ROOT/"results/full_residual_two_episode_fit.csv",index=False)
    s=d.groupby(["cohort","step"])[["mse","dc","within"]].mean()
    print(s,flush=True)


if __name__=="__main__":
    run()
