"""Train an independent cross-window state on real measured or self-issued paths."""
import argparse
import math
import time
import pandas as pd
import torch
from research.temporal_residual.evaluation import load_block,origins
from research.residual_autoresearch.window import DifferentiableNative,Foundation
from research.residual_autoresearch.data import long_fit
from .model import Closure
from .capture import DenoiserReplay
from .common import OUT,MODELS,SRC,SEEDS,job,ck_name,save_model,sha,objective,rel_mse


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


def train(kind,seed,task,steps,base,data,val,bank,cut=None,pilot_snapshot=False,explicit_bias=False,suffix=""):
    width=32;name=ck_name(task,kind+suffix,seed,width);dest=MODELS/(name+".pt")
    curve=OUT/("curve-"+name+".csv")
    if dest.exists() and curve.exists():return
    limit=cut or steps
    cfg=dict(task=task,kind=kind,width=width,steps=steps,seed=seed,simple=SEEDS[seed],lr=.0005,batch=4,
             cut=limit,suffix=suffix,explicit_bias=explicit_bias,policy="measured" if task=="lttta" or kind=="TEACHER" else ("fixed" if kind=="FIXED" else "current"),
             gradient="physical feedback detached; latent unrolled 9 windows",selection="minimum validation dynamic after first quarter")
    native=base.net.base.native
    with job(name,"direct-FULL","train",cfg,limit*9+64 if bank is None else 60) as stat:
        start=native.calls;torch.manual_seed(seed);net=Closure(kind,width).cuda();opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=.002)
        if explicit_bias:net.coarse[2].explicit_bias=True
        rng=torch.Generator().manual_seed(seed+707);best=float("inf");rows=[];buf=[]
        torch.cuda.reset_peak_memory_stats()
        for i in range(1,limit+1):
            ids=torch.randint(len(data[0]),(4,),generator=rng)
            if i==1:torch.cuda.synchronize();tic=time.perf_counter()
            pred=path(net,base,task,data,ids,bank)
            l=torch.stack([objective(q,y[ids]) for q,y in zip(pred,data[1:])]).mean()
            if i==1:torch.cuda.synchronize();stat["first_forward_seconds"]=time.perf_counter()-tic;tic=time.perf_counter()
            opt.zero_grad();l.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not torch.isfinite(g):raise FloatingPointError(i)
            opt.step();buf.append(float(l));
            if i==1:stat["first_backward_step_seconds"]=time.perf_counter()-tic
            stat["peak_mib"]=torch.cuda.max_memory_allocated()/2**20;stat["calls"]=native.calls-start
            opt.param_groups[0]["lr"]=cfg["lr"]*(.12+.88*(1+math.cos(math.pi*i/steps))/2)
            if i in (1,steps//4,steps//2,limit):
                mse,dynamic=validate(net,base,task,val);stat["calls"]=native.calls-start
                rows.append(dict(step=i,train=sum(buf)/len(buf),mse=mse,dynamic=dynamic,grad=float(g)))
                buf=[]
                pd.DataFrame(rows).to_csv(curve.with_suffix(".partial.csv"),index=False)
                if pilot_snapshot and i==65:
                    pilot_dir=OUT/"pilots";pilot_dir.mkdir(exist_ok=True)
                    torch.save(dict(weights=net.state_dict(),config=dict(cfg,best_step=65),seed=seed,
                                    simple_seed=SEEDS[seed],source_sha=sha(SRC)),
                               pilot_dir/"RESET-337-step65.pt")
                if i>1 and (cut is None or i==cut) and dynamic<best:
                    best=dynamic;save_model(net,name,seed,dict(cfg,best_step=i))
        pd.DataFrame(rows).to_csv(curve,index=False)
        curve.with_suffix(".partial.csv").unlink()
        stat.update(result=dest.name,sha256=sha(dest),parameters=sum(v.numel() for v in net.parameters()))
        print(name,rows,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("task",choices=["unobserved","lttta"]);ap.add_argument("--seeds",nargs="+",type=int,default=[337]);ap.add_argument("--kinds",nargs="+",required=True);ap.add_argument("--steps",type=int);ap.add_argument("--cut",type=int);ap.add_argument("--capture",action="store_true");ap.add_argument("--pilot-snapshot",action="store_true");ap.add_argument("--explicit-bias",action="store_true");ap.add_argument("--suffix",choices=["260"],default="");args=ap.parse_args()
    if args.suffix and (args.cut or args.task!="unobserved" or (args.steps or 260)!=260):raise ValueError("260 suffix is reserved for full B fits")
    if args.explicit_bias:
        from .common import read
        assert read(OUT/"bias-profile.json")["enabled"]
    if args.pilot_snapshot and (args.task!="unobserved" or args.kinds!=["RESET"] or args.seeds!=[337]):raise ValueError("pilot is RESET seed 337")
    data=blocks("fit");val=blocks("validation")
    for seed in args.seeds:
        native=DifferentiableNative();base=Foundation(args.task,SEEDS[seed],native);banks={}
        replay=None
        if args.capture:
            import json
            profile=json.loads((OUT/"capture-profile.json").read_text())
            assert profile["exact"] and profile["capture_seconds"]<.85*min(profile["original_seconds"])
            replay=DenoiserReplay(native,4);replay.enable()
        for kind in args.kinds:
            src="measured" if args.task=="lttta" or kind=="TEACHER" else ("fixed" if kind=="FIXED" else None)
            if src and src not in banks:
                with job(f"BANK-{args.task}-{src}-{seed}","source","sampling",dict(seed=seed,simple=SEEDS[seed],source=src),250) as stat:
                    start=native.calls;banks[src]=sample_bank(data,base,src);stat["calls"]=native.calls-start
            train(kind,seed,args.task,args.steps or (260 if args.task=="unobserved" else 650),base,data,val,banks.get(src),args.cut,args.pilot_snapshot,args.explicit_bias,args.suffix)
        if replay is not None and replay.warm_denoisers:
            from .common import append
            append(dict(event="account",id="capture-warmup",seed=seed,calls=replay.warm_denoisers//4,denoiser_calls=replay.warm_denoisers))
if __name__=="__main__":main()

