import json
import time
import numpy as np
import pandas as pd
import torch
from research.structured_residual.core import Native
from research.residual_20to20.data import digest
from ..common import base_model,forecast,write_json,configure
from .data import C,LONG,CACHE,get
from .model import LongHead
from .roll import collect


def flatten(h0,h,b,f,y):
    return (h0,*[x.flatten(0,1) for x in (h,b,f,y)])


def common_arrays(raw,spec):
    h0,b,y=[x.cuda() for x in raw[:3]]
    h=torch.cat((h0.unsqueeze(1),b[:,:-1]),1)
    f=forecast(spec,h.flatten(0,1),b.flatten(0,1)).reshape_as(b)
    return flatten(h0,h,b,f,y)


def local_arrays(raw,ids):
    h0,h,b,f,y=raw
    ix=(ids[:,None]*10+torch.arange(10,device=ids.device)).flatten()
    return h0[ids],h[ix],b[ix],f[ix],y[ix]


def feed(m,data,ix,mu,sd):
    h0,h,b,f,y=data
    d,a=m(h0[ix//10],h[ix],b[ix],f[ix],(ix%10)/9,mu,sd)
    return d+a-(y[ix]-f[ix])


def optim_stage(model,opt,data,seed,start,end,mu,sd):
    rng=np.random.default_rng(seed+start+73)
    draws=rng.integers(len(data[1]),size=(end-start,16))
    for j,ids in enumerate(draws,start+1):
        for g in opt.param_groups:
            g["lr"]=.0009 if j<=450 else .00045 if j<=900 else .00025
        err=feed(model,data,torch.as_tensor(ids,device=mu.device),mu,sd)
        loss=(err/.02).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()


@torch.no_grad()
def validate(m,raw,common,spec,native,own):
    if own:
        p=collect(native,common[0],spec,m)[3]
        return float((p-raw[2].cuda()).square().mean())
    ids=torch.arange(len(common[1]),device="cuda")
    return torch.cat([feed(m,common,ix,*spec[2:]) for ix in ids.split(32)]).square().mean().item()


def fit(kind,seed,raw,vraw,common,vc,spec,native,steps):
    mu,sd=spec[2:]
    torch.manual_seed(seed)
    m=LongHead(kind).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0009,weight_decay=.0001)
    log=[]
    tic=time.monotonic()
    best={}
    def check(method,step):
        mse=validate(m,vraw,vc,spec,native,method=="own")
        log.append(dict(seed=seed,kind=kind,training=method,step=step,validation=mse))
        path=LONG/f"{kind}-{method}-{seed}-selected.pt"
        if method not in best or mse<best[method]:
            best[method]=mse
            torch.save(dict(kind=kind,step=step,model=m.state_dict()),path)
        return mse
    methods=("own","common") if kind in ("direct","anchor") else ("own",)
    for method in methods:
        check(method,0)
    optim_stage(m,opt,common,seed,0,450,mu,sd)
    warm=CACHE/f"{kind}-warm-{seed}.pt"
    torch.save(dict(model=m.state_dict(),opt=opt.state_dict()),warm)
    for method in methods:
        state=torch.load(warm,map_location="cuda")
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        check(method,450)
        for start,end in ((450,900),(900,steps)):
            if end<=start:
                continue
            rng=np.random.default_rng(seed+start)
            ix=np.concatenate([i*8+rng.choice(8,2,replace=False) for i in range(len(common[0])//8)])
            ids=torch.as_tensor(ix,device="cuda")
            data=local_arrays(common,ids)
            if method=="own":
                histories,bases,ff,_=collect(native,data[0],spec,m)
                data=flatten(data[0],histories,bases,ff,data[-1].reshape_as(bases))
            optim_stage(m,opt,data,seed,start,end,mu,sd)
            check(method,end)
        torch.save(dict(kind=kind,step=steps,model=m.state_dict()),LONG/f"{kind}-{method}-{seed}-last.pt")
    pd.DataFrame(log).to_csv(LONG/f"training-{kind}-{seed}.csv",index=False)
    print(kind,seed,"steps",steps,"best",best,"seconds",round(time.monotonic()-tic,1),flush=True)


def main():
    configure()
    native=Native()
    raw,vraw=get("fit"),get("selection")
    # Use a separate, quick pilot checkpoint to determine continuation budget.
    for seed in C["seeds"]:
        spec=base_model(seed)
        common,vc=common_arrays(raw,spec),common_arrays(vraw,spec)
        if seed==42:
            torch.manual_seed(seed)
            pilot=LongHead("anchor").cuda()
            opt=torch.optim.AdamW(pilot.parameters(),lr=.0009,weight_decay=.0001)
            base=validate(pilot,vraw,vc,spec,native,True)
            optim_stage(pilot,opt,common,seed,0,450,*spec[2:])
            after=validate(pilot,vraw,vc,spec,native,True)
            budget=1500 if after<.99*base else 900
            write_json(LONG/"pilot.json",dict(base=base,anchor450=after,budget=budget))
        for kind in C["arms"]:
            path=LONG/f"training-{kind}-{seed}.csv"
            if not path.exists():
                fit(kind,seed,raw,vraw,common,vc,spec,native,budget)
        del common,vc
    bindings={p.name:digest(p) for p in LONG.glob("*-selected.pt")}
    write_json(LONG/"lock.json",dict(weights=bindings,arms=C["arms"],seeds=C["seeds"],budget=budget,
                                    protocol=digest(__import__("pathlib").Path(__file__).with_name("protocol.json"))))


if __name__=="__main__":
    main()
