import argparse
import pandas as pd
import torch
from .data import long_fit
from .joint import loss
from .measured import collect
from .record import OUT,MODELS,SEEDS,experiment
from .window import Foundation,DifferentiableNative
from .poles import coordinates,Poles


@torch.no_grad()
def pack(data):
    z,h,b,p,prior,y=data
    x=[];c=[]
    for i in range(0,len(h),12):
        a,k=coordinates(h[i:i+12],b[i:i+12],p[i:i+12],prior[i:i+12]);x.append(a);c.append(k)
    return torch.cat(x),torch.cat(c),y-p


def train(kind,seed,steps,fit,val,split):
    dest=MODELS/f"{kind}-{seed}-{steps}.pt"
    if dest.exists():return
    cfg=dict(seed=seed,simple_seed=SEEDS[seed],batch=8,width=32,steps=steps,lr=.0012,source="same measured windows as W")
    with experiment(dest.stem,"S-NR" if kind=="F-POLE" else "F-POLE","Compare bounded hidden-state evolution to a one-lag driven map",cfg) as stat:
        torch.manual_seed(seed);net=Poles(kind).cuda()
        rng=torch.Generator().manual_seed(4700+seed)
        opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.0003);rows=[]
        for i in range(1,steps+1):
            ids=torch.randint(len(fit[0]),(8,),generator=rng)
            p=net(fit[0][ids],fit[1][ids]);l=loss(p,fit[2][ids])
            opt.zero_grad();l.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not torch.isfinite(g):raise FloatingPointError(i)
            opt.step()
            if i in (1,100,350,700,1000,steps):
                with torch.no_grad():
                    e=torch.cat([net(val[0][k:k+8],val[1][k:k+8])-val[2][k:k+8] for k in range(0,len(val[0]),8)])
                    d=e-e.mean(2,keepdim=True)
                    rows.append(dict(step=i,loss=float(l),mse=float(e[:split].square().mean()),dynamic=float(d[:split].square().mean()),
                                     lttta_mse=float(e[split:].square().mean()),lttta_dynamic=float(d[split:].square().mean()),grad=float(g)))
        torch.save(dict(kind=kind,seed=seed,simple_seed=SEEDS[seed],steps=steps,model=net.state_dict()),dest)
        pd.DataFrame(rows).to_csv(OUT/f"curve-{dest.stem}.csv",index=False)
        stat.update(result=dest.name,parameters=sum(p.numel() for p in net.parameters()))
        print(dest.stem,rows[-1],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--steps",type=int,default=700);ap.add_argument("--seeds",nargs="+",type=int,default=[271]);ap.add_argument("--kinds",nargs="+",default=["F-POLE","F-FIR"]);a=ap.parse_args()
    raw=long_fit()
    for seed in a.seeds:
        base=Foundation("lttta",SEEDS[seed],DifferentiableNative())
        with experiment(f"F-SOURCE-{seed}-{a.steps}","W-SOURCE","Encode legal complex state coordinates",dict(seed=seed,simple_seed=SEEDS[seed])) as stat:
            data,_=collect("fit",base,raw);fit=pack(data);del data
            data,split=collect("validation",base,None);val=pack(data);del data
            stat["calls"]=base.net.base.native.calls
        for k in a.kinds:train(k,seed,a.steps,fit,val,split)
