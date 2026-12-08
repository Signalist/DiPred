"""Short and measured-stream training on their strong frozen reference."""
import argparse
import pandas as pd
import torch
from research.temporal_residual.data import panel
from research.temporal_residual.evaluation import origins,load_block
from .record import OUT,MODELS,SEEDS,experiment
from .window import Window,DifferentiableNative,Foundation
from .joint import loss
from .data import long_fit


@torch.no_grad()
def collect(role,spec,raw):
    h,b,y,_=panel(role);arrays=[[] for _ in range(6)]
    def gather(z,x,base,t,prev):
        p,b,tile=spec.issue(z,x,0,prev,base)
        for col,v in zip(arrays,[z,x,b,p,prev,t]):col.append(v)
        return tile
    for i in range(0,len(h),8):
        x=h[i:i+8];gather(x,x,b[i:i+8],y[i:i+8],torch.zeros_like(x[:,:,:1]))
    count=len(h)
    if role=="fit":blocks=raw.unflatten(0,(-1,5))[:,[1,3]].flatten(0,1).split(20,2)
    else:blocks=[load_block(origins(role),j) for j in range(10)]
    for i in range(0,len(blocks[0]),8):
        z=blocks[0][i:i+8];prev=torch.zeros_like(z[:,:,:1])
        for j in range(9):
            x=blocks[j][i:i+8].contiguous();t=blocks[j+1][i:i+8]
            tile=gather(z,x,None,t,prev)
            prev=(t-tile).mean(2,keepdim=True)
    return tuple(torch.cat(v) for v in arrays),count


@torch.no_grad()
def validation(net,data,split):
    rows=[]
    for lo,hi in [(0,split),(split,len(data[0]))]:
        err=[]
        for i in range(lo,hi,8):
            z,h,b,p,prev,y=(v[i:min(i+8,hi)] for v in data)
            q=net(z,h,b,p,prev,0)
            err.append(q-y)
        e=torch.cat(err)
        rows.extend([float(e.square().mean()),float((e-e.mean(2,keepdim=True)).square().mean())])
    return rows


def train(kind,seed,steps,fit,val,split):
    dest=MODELS/f"{kind}-{seed}-{steps}.pt"
    if dest.exists(): return
    eid=dest.stem
    cfg=dict(steps=steps,batch=8,head_seed=seed,simple_seed=SEEDS[seed],lr=.0007,source="1189 measured short + 82x9 measured long",foundation="spectral-plain",objective="dynamic + .5 mean")
    with experiment(eid,"S-D" if kind=="W-MIX" else "W-MIX","Compare learned displacement with same-cell temporal reconstruction",cfg) as cost:
        torch.manual_seed(seed);net=Window(kind).cuda()
        net.legacy_sum_order=(steps==500)
        gen=torch.Generator().manual_seed(3101+seed)
        opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.0001);rows=[]
        for i in range(1,steps+1):
            ids=torch.randint(len(fit[0]),(8,),generator=gen)
            z,h,b,p,prev,y=(v[ids] for v in fit)
            q=net(z,h,b,p,prev,0);l=loss(q,y)
            opt.zero_grad();l.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not torch.isfinite(grad): raise FloatingPointError(i)
            opt.step()
            if i in (1,100,250,500,800,steps):
                a,bm,c,d=validation(net,val,split)
                rows.append(dict(step=i,loss=float(l),mse=a,dynamic=bm,lttta_mse=c,lttta_dynamic=d,gradient=float(grad)))
        torch.save(dict(model=net.state_dict(),kind=kind,seed=seed,simple_seed=SEEDS[seed],steps=steps),dest)
        pd.DataFrame(rows).to_csv(OUT/f"curve-{eid}.csv",index=False)
        cost.update(result=dest.name,parameters=sum(p.numel() for p in net.parameters()))
        print(eid,rows[-1],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--steps",type=int,default=500);ap.add_argument("--kinds",nargs="+",default=["W-MIX","W-WARP"]);ap.add_argument("--seeds",nargs="+",type=int,default=[271]);a=ap.parse_args()
    raw=long_fit()
    for seed in a.seeds:
        native=DifferentiableNative();base=Foundation("lttta",SEEDS[seed],native)
        with experiment(f"W-SOURCE-{seed}-{a.steps}","B0","Compute frozen strong reference on measured source histories",dict(simple_seed=SEEDS[seed],head_seed=seed)) as stat:
            fit,_=collect("fit",base,raw);val,split=collect("validation",base,None);stat["calls"]=native.calls
        for kind in a.kinds:train(kind,seed,a.steps,fit,val,split)
