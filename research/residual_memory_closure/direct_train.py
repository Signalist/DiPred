"""Fit order-preserving and projected direct networks on identical measured windows."""
import argparse
import math
import time
import pandas as pd
import torch
from research.residual_autoresearch.data import long_fit
from research.residual_autoresearch.measured import collect
from research.residual_autoresearch.window import Foundation,DifferentiableNative
from .model import Closure
from .common import OUT,SEEDS,MODELS,save_model,ck_name,job,objective,rel_mse,sha


@torch.no_grad()
def evaluate(net,arrays,split):
    _,h,b,p,_,y=arrays
    diffs=[]
    for begin in range(0,len(y),12):
        s=slice(begin,begin+12);q,*_=net.correct(h[s],b[s],p[s]);diffs.append(q-y[s])
    e=torch.cat(diffs)
    vals=[]
    for q in (e[:split],e[split:]):
        vals.extend(float(v) for v in rel_mse(q,torch.zeros_like(q)))
    return vals


def train(k,seed,width,steps,fit,val,split):
    name=ck_name("direct",k,seed,width);dest=MODELS/(name+".pt")
    if dest.exists():return
    cfg=dict(kind=k,width=width,task="direct",updates=steps,batch=8,lr=.00065,seed=seed,simple=SEEDS[seed],selection="mean relative dynamic on validation A/C")
    with job(name,"K-"+k,"train",cfg) as stat:
        torch.manual_seed(seed);net=Closure(k,width).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=.002)
        gen=torch.Generator().manual_seed(seed+116)
        base=evaluate(net,val,split);rows=[];best=float("inf");buf=[]
        for i in range(1,steps+1):
            ids=torch.randint(len(fit[-1]),(cfg["batch"],),generator=gen)
            _,h,b,p,_,y=(a[ids] for a in fit)
            q,*_=net.correct(h,b,p)
            l=objective(q,y)
            opt.zero_grad();l.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not torch.isfinite(g):raise FloatingPointError(i)
            opt.step();buf.append(float(l))
            opt.param_groups[0]["lr"]=cfg["lr"]*(.12+.88*(1+math.cos(math.pi*i/steps))/2)
            if i in (1,100,400,800,steps):
                v=evaluate(net,val,split);metric=(v[1]/base[1]+v[3]/base[3])/2
                rows.append(dict(step=i,training=sum(buf)/len(buf),grad=float(g),a_mse=v[0],a_dynamic=v[1],c_mse=v[2],c_dynamic=v[3],relative=metric))
                buf=[]
                if i>=100 and metric<best:
                    best=metric;save_model(net,name,seed,dict(cfg,best_step=i))
        pd.DataFrame(rows).to_csv(OUT/("curve-"+name+".csv"),index=False)
        stat.update(result=dest.name,sha256=sha(dest),parameters=sum(p.numel() for p in net.parameters()),best=best)
        print(name,rows,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS));ap.add_argument("--steps",type=int,default=1600);args=ap.parse_args()
    raw=long_fit()
    for seed in args.seeds:
        native=DifferentiableNative();spec=Foundation("lttta",SEEDS[seed],native)
        with job(f"MEASURED-{seed}","source","sampling",dict(seed=seed,simple=SEEDS[seed],source="1189 + 82x9"),300) as stat:
            fit,_=collect("fit",spec,raw);val,split=collect("validation",spec,None);stat["calls"]=native.calls
        for k,w in [("POOL",32),("FULL",32)]+([("FULL",64)] if seed==337 else []):
            train(k,seed,w,args.steps,fit,val,split)
if __name__=="__main__":main()

