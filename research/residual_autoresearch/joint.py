"""Train continuously through two physical forecast windows. Each live prefix is reissued."""
import argparse
import time
import numpy as np
import pandas as pd
import torch
from .data import long_fit
from research.temporal_residual.evaluation import origins,load_block
from .record import OUT,MODELS,SEEDS,experiment,write
from .window import Foundation,Window,DifferentiableNative


def loss(p,y):
    e=(p-y)/.02
    mu=e.mean(2,keepdim=True)
    return (e-mu).square().mean()+.5*mu.square().mean()


@torch.no_grad()
def validate(net,foundation,blocks):
    h=blocks[0];zero=torch.zeros_like(h[:,:,:1]);ms=[];dy=[]
    for j in range(9):
        p,b,_=foundation.issue(blocks[0],h,j,zero)
        h=net(blocks[0],h,b,p,zero,j)
        e=h-blocks[j+1]
        ms.append(float(e.square().mean()));dy.append(float((e-e.mean(2,keepdim=True)).square().mean()))
    return np.mean(ms),np.mean(dy)


@torch.no_grad()
def fixed_bank(foundation,blocks):
    h=blocks[0];bank=[h]
    for j in range(8):
        fields=[]
        for z,x in zip(blocks[0].split(8),h.split(8)):
            fields.append(foundation.issue(z,x,j,torch.zeros_like(z[:,:,:1]))[0])
        h=torch.cat(fields);bank.append(h)
    return bank


def gradcheck(native,x):
    x=x.detach().requires_grad_(True)
    torch.manual_seed(950);direction=torch.randn_like(x)
    y=native(x)
    with torch.no_grad(): ref=native(x.detach())
    assert torch.equal(y,ref)
    probe=torch.randn_like(y)/y.numel()**.5
    g=torch.autograd.grad((y*probe).sum(),x)[0]
    exact=float((g*direction).sum())
    with torch.no_grad():
        fd=[float((((native(x+eps*direction)-native(x-eps*direction))/(2*eps))*probe).sum()) for eps in (1e-4,3e-5,1e-5)]
    assert torch.isfinite(g).all() and g.abs().max()>0 and all(v.grad is None and not v.requires_grad for v in native.parameters())
    return dict(max_forward_difference=float((y-ref).abs().max()),adjoint=exact,finite_difference=fd,
                input_grad_norm=float(g.norm()),frozen_parameters=sum(p.numel() for p in native.parameters()))


def train(kind,seed,steps,blocks,val,fixed,base,native):
    path=MODELS/f"{kind}-{seed}-{steps}.pt"
    if path.exists():return
    torch.manual_seed(seed);net=Window(kind).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.0001)
    net.legacy_sum_order=(steps==180 and kind!="J-Z")
    gen=torch.Generator().manual_seed(3101+seed)
    cfg=dict(head_seed=seed,simple_seed=SEEDS[seed],steps=steps,batch=3,loss="dynamic + .5 mean",unroll=2,
             lr=.0007,foundation="episode_plain",source="all 205 fit origins",fixed_policy="episode_plain")
    eid=path.stem
    with experiment(eid,"B0" if kind=="J-T" else "J-T","Test rollout distribution, gradient path or inferred condition",cfg) as cost:
        start=native.calls;rows=[]
        torch.cuda.reset_peak_memory_stats();tic=time.perf_counter()
        for i in range(1,steps+1):
            ids=torch.randint(len(blocks[0]),(3,),generator=gen)
            j=int(torch.randint(8,(1,),generator=gen))
            initial=blocks[0][ids];h=initial;prior=torch.zeros_like(initial[:,:,:1])
            with torch.no_grad():
                for k in range(j):
                    if kind in ("J-T","J-Z"): h=blocks[k][ids]
                    if kind=="J-F": h=fixed[k][ids]
                    p,b,_=base.issue(initial,h,k,prior)
                    h=net(initial,h,b,p,prior,k)
                if kind in ("J-T","J-Z"): h=blocks[j][ids]
                if kind=="J-F": h=fixed[j][ids]
            p,b,_=base.issue(initial,h,j,prior)
            first=net(initial,h,b,p,prior,j)
            if kind in ("J-T","J-Z"): h=blocks[j+1][ids]
            elif kind=="J-F": h=fixed[j+1][ids]
            elif kind=="J-R": h=first.detach()
            else: h=first
            p,b,_=base.issue(initial,h,j+1,prior)
            second=net(initial,h,b,p,prior,j+1)
            a=loss(first,blocks[j+1][ids]);c=loss(second,blocks[j+2][ids])
            if i==1:
                through=torch.autograd.grad(c,first,allow_unused=True,retain_graph=True)[0]
                gradient=0. if through is None else float(through.norm())
                if kind in ("J-G","J-C"): assert gradient>0
                else: assert gradient==0
            opt.zero_grad();((a+c)/2).backward()
            g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not torch.isfinite(g): raise FloatingPointError((kind,i))
            opt.step()
            if i in (1,40,90,180,320,steps):
                ms,dy=validate(net,base,val)
                rows.append(dict(step=i,train=float((a+c)/2),mse=ms,dynamic=dy,grad=float(g),
                             previous_output_grad=gradient,elapsed=time.perf_counter()-tic))
        assert all(p.grad is None for p in native.parameters())
        torch.save(dict(kind=kind,seed=seed,simple_seed=SEEDS[seed],steps=steps,model=net.state_dict()),path)
        pd.DataFrame(rows).to_csv(OUT/f"curve-{eid}.csv",index=False)
        cost.update(calls=native.calls-start,result=path.name,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                    parameters=sum(p.numel() for p in net.parameters()))
        print(eid,rows[-1],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--kinds",nargs="+",default=["J-T","J-F","J-R","J-G","J-C"]);ap.add_argument("--seeds",nargs="+",type=int,default=[271]);ap.add_argument("--steps",type=int,default=180);a=ap.parse_args()
    native=DifferentiableNative()
    blocks=[x.contiguous() for x in long_fit().split(20,2)]
    val=[load_block(origins("validation")[:8],i) for i in range(10)]
    if not (OUT/"gradient-check.json").exists():
        with experiment("GRAD-NATIVE","B0","Match native forward and directional derivative",dict(seed=950)) as stat:
            before=native.calls
            write(OUT/"gradient-check.json",gradcheck(native,val[0][:2]))
            stat.update(calls=native.calls-before,result="gradient-check.json")
    for seed in a.seeds:
        base=Foundation("unobserved",SEEDS[seed],native)
        fixed=None
        if "J-F" in a.kinds:
            with experiment(f"F-BANK-{seed}-{a.steps}","B0","Fixed policy histories sampled once",dict(seed=seed,backbone_seed=SEEDS[seed])) as stats:
                start=native.calls;fixed=fixed_bank(base,blocks);stats["calls"]=native.calls-start
        for kind in a.kinds:train(kind,seed,a.steps,blocks,val,fixed,base,native)
