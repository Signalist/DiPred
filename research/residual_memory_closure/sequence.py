"""Train an independent cross-window state on real measured or self-issued paths."""
import argparse
import math
import pandas as pd
import torch
from research.temporal_residual.evaluation import load_block,origins
from research.residual_autoresearch.window import DifferentiableNative,Foundation
from research.residual_autoresearch.data import long_fit
from .model import Closure
from .common import OUT,MODELS,SEEDS,job,ck_name,save_model,sha,objective,rel_mse


def blocks(role):
    if role=="fit":return list(long_fit().split(20,2))
    ids=origins(role)
    return [load_block(ids,j) for j in range(10)]


@torch.no_grad()
def sample_bank(data,base,source):
    hs=[];bs=[];ps=[]
    h=data[0];prior=torch.zeros_like(h[:,:,:1])
    for j in range(9):
        if source=="measured":h=data[j]
        parts=[base.issue(data[0][s:s+8],h[s:s+8].contiguous(),j,prior[s:s+8]) for s in range(0,len(h),8)]
        p,b,tile=[torch.cat(col) for col in zip(*parts)]
        hs.append(h);bs.append(b);ps.append(p)
        if source=="measured":prior=(data[j+1]-tile).mean(2,keepdim=True)
        h=p
    return hs,bs,ps


def path(net,base,task,data,ids,bank=None):
    initial=data[0][ids];h=initial;issued=[];z=anchor=scale=None;prior=torch.zeros_like(h[:,:,:1])
    for j in range(9):
        if bank is None:
            with torch.no_grad():p,b,tile=base.issue(initial,h.contiguous(),j,prior)
        else:h,b,p=(v[j][ids] for v in bank)
        q,z,anchor,scale,_=net.correct(h,b,p,z,anchor,scale)
        issued.append(q)
        if task=="lttta":
            y=data[j+1][ids];z=net.reveal(z,q,y,scale,"normal")
            if bank is None:prior=(y-tile).mean(2,keepdim=True)
            h=y
        else:h=q.detach()
    return issued


@torch.no_grad()
def validate(net,base,task,data):
    pred=path(net,base,task,data,torch.arange(len(data[0])))
    scores=[rel_mse(p,y) for p,y in zip(pred,data[1:])]
    return [float(torch.stack(v).mean()) for v in zip(*scores)]


def train(kind,seed,task,steps,base,data,val,bank):
    width=32;name=ck_name(task,kind,seed,width);dest=MODELS/(name+".pt")
    if dest.exists():return
    cfg=dict(task=task,kind=kind,width=width,steps=steps,seed=seed,simple=SEEDS[seed],lr=.0005,batch=4,
             policy="measured" if task=="lttta" or kind=="TEACHER" else ("fixed" if kind=="FIXED" else "current"),
             gradient="physical feedback detached; latent unrolled 9 windows",selection="minimum validation dynamic after first quarter")
    native=base.net.base.native
    with job(name,"direct-FULL","train",cfg,steps*9+60 if bank is None else 60) as stat:
        start=native.calls;torch.manual_seed(seed);net=Closure(kind,width).cuda();opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=.002)
        rng=torch.Generator().manual_seed(seed+707);best=float("inf");rows=[];buf=[]
        for i in range(1,steps+1):
            ids=torch.randint(len(data[0]),(4,),generator=rng)
            pred=path(net,base,task,data,ids,bank)
            l=torch.stack([objective(q,y[ids]) for q,y in zip(pred,data[1:])]).mean()
            opt.zero_grad();l.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not torch.isfinite(g):raise FloatingPointError(i)
            opt.step();buf.append(float(l));stat["calls"]=native.calls-start
            opt.param_groups[0]["lr"]=cfg["lr"]*(.12+.88*(1+math.cos(math.pi*i/steps))/2)
            if i in (1,steps//4,steps//2,steps):
                mse,dynamic=validate(net,base,task,val);stat["calls"]=native.calls-start
                rows.append(dict(step=i,train=sum(buf)/len(buf),mse=mse,dynamic=dynamic,grad=float(g)))
                buf=[]
                if i>1 and dynamic<best:
                    best=dynamic;save_model(net,name,seed,dict(cfg,best_step=i))
        pd.DataFrame(rows).to_csv(OUT/("curve-"+name+".csv"),index=False)
        stat.update(result=dest.name,sha256=sha(dest),parameters=sum(v.numel() for v in net.parameters()))
        print(name,rows,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("task",choices=["unobserved","lttta"]);ap.add_argument("--seeds",nargs="+",type=int,default=[337]);ap.add_argument("--kinds",nargs="+",required=True);args=ap.parse_args()
    data=blocks("fit");val=blocks("validation")
    for seed in args.seeds:
        native=DifferentiableNative();base=Foundation(args.task,SEEDS[seed],native);banks={}
        for kind in args.kinds:
            src="measured" if args.task=="lttta" or kind=="TEACHER" else ("fixed" if kind=="FIXED" else None)
            if src and src not in banks:
                with job(f"BANK-{args.task}-{src}-{seed}","source","sampling",dict(seed=seed,simple=SEEDS[seed],source=src),250) as stat:
                    start=native.calls;banks[src]=sample_bank(data,base,src);stat["calls"]=native.calls-start
            train(kind,seed,args.task,260 if args.task=="unobserved" else 650,base,data,val,banks.get(src))
if __name__=="__main__":main()

