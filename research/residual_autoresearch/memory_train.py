"""Fit two equal-width readouts on one fixed policy, then score their own live rollouts."""
import argparse
import pandas as pd
import torch
from research.temporal_residual.evaluation import origins,load_block
from .data import long_fit
from .joint import loss
from .memory import Memory,modes
from .record import SEEDS,OUT,MODELS,experiment
from .window import Foundation,DifferentiableNative


@torch.no_grad()
def collect(blocks,base):
    z=blocks[0];h=z;init=modes(z);xs=[];ps=[];targets=[]
    for j in range(9):
        q=torch.cat([base.issue(a.contiguous(),b.contiguous(),j,torch.zeros_like(a[:,:,:1]))[0] for a,b in zip(z.split(8),h.split(8))])
        xs.append(modes(h));ps.append(modes(q));targets.append(blocks[j+1]-q);h=q
    return init,torch.cat(xs),torch.cat(ps),torch.cat(targets)


def sample(net,data,ids):
    anchor,current,issued,y=data
    origin=ids%len(anchor);age=ids//len(anchor)
    return net(anchor[origin],current[ids],issued[ids],age),y[ids]


def train(kind,seed,steps,fit,val):
    dest=MODELS/f"{kind}-{seed}-{steps}.pt"
    if dest.exists():return
    cfg=dict(head_seed=seed,simple_seed=SEEDS[seed],steps=steps,batch=8,lr=.0008,oscillators=12,
             origins=205,source="9 fixed episode_plain windows",loss="dynamic + .5 mean")
    with experiment(dest.stem,"J-F","Read phase from ordered initial versus latest issued history",cfg) as cost:
        torch.manual_seed(seed);net=Memory(kind).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.0003)
        rng=torch.Generator().manual_seed(5210+seed);rows=[]
        for i in range(1,steps+1):
            ids=torch.randint(len(fit[-1]),(8,),generator=rng)
            p,y=sample(net,fit,ids);l=loss(p,y);opt.zero_grad();l.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not torch.isfinite(grad):raise FloatingPointError(i)
            opt.step()
            if i in (1,100,350,600,steps):
                with torch.no_grad():
                    errors=[]
                    for sub in torch.arange(len(val[-1])).split(8):
                        p,y=sample(net,val,sub);errors.append(p-y)
                    e=torch.cat(errors);d=e-e.mean(2,keepdim=True)
                    rows.append(dict(step=i,train=float(l),mse=float(e.square().mean()),dynamic=float(d.square().mean()),gradient=float(grad)))
        torch.save(dict(kind=kind,seed=seed,simple_seed=SEEDS[seed],steps=steps,model=net.state_dict()),dest)
        pd.DataFrame(rows).to_csv(OUT/f"curve-{dest.stem}.csv",index=False)
        cost.update(result=dest.name,parameters=sum(v.numel() for v in net.parameters()))
        print(dest.stem,rows[-1],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--steps",type=int,default=850);ap.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS));a=ap.parse_args()
    fitblocks=long_fit().split(20,2);valblocks=[load_block(origins("validation"),j) for j in range(10)]
    for seed in a.seeds:
        native=DifferentiableNative();base=Foundation("unobserved",SEEDS[seed],native)
        with experiment(f"M-SOURCE-{seed}-{a.steps}","J-F","Fixed policy supervision for persistent oscillator",dict(seed=seed,simple_seed=SEEDS[seed])) as cost:
            fit=collect(fitblocks,base);val=collect(valblocks,base);cost["calls"]=native.calls
        for k in ("M-ANCH","M-CURRENT"):train(k,seed,a.steps,fit,val)
