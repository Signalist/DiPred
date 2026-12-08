"""Fit source-only matched models. All model outputs here represent (Y−SimpleRes)/0.02."""
import argparse
import pandas as pd
import torch
from research.temporal_residual.data import panel,correction,simple
from .record import OUT,MODELS,SEEDS,experiment
from .state import State,inputs,KINDS


@torch.no_grad()
def dataset(role,spec):
    h,b,y,meta=panel(role)
    s=torch.cat([p+correction(spec,x,p) for x,p in zip(h.split(16),b.split(16))])
    return inputs(h,b,s),((y-s)/.02),meta


def evaluate(model,data):
    u,e,_=data
    with torch.no_grad():
        err=torch.cat([model(x)-t for x,t in zip(u.split(6),e.split(6))])
        return dict(mse=float(err.square().mean())*.02**2,dynamic=float((err-err.mean(2,keepdim=True)).square().mean())*.02**2)


def train(kind,newseed,steps,fit,val):
    seed=SEEDS[newseed]
    torch.manual_seed(newseed)
    net=State(kind).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    gen=torch.Generator().manual_seed(10000+newseed)
    path=MODELS/f"{kind}-{newseed}-{steps}.pt"
    if path.exists(): return
    cfg=dict(head_seed=newseed,simple_seed=seed,steps=steps,batch=6,width=16,lr=.001,loss="physical MSE / .02²")
    compare={"S-LT":"B0","S-LR":"S-LT","S-NT":"S-LT","S-NR":"S-NT","S-D":"S-NR"}[kind]
    eid=f"{kind}-{newseed}-{steps}"
    with experiment(eid,compare,"Matched local transition structure and training-state source",cfg) as cost:
        rows=[]
        for i in range(1,steps+1):
            ids=torch.randint(len(fit[0]),(6,),generator=gen)
            u,t=fit[0][ids],fit[1][ids]
            p=net(u,t if net.mode=="teacher" else None)
            loss=(p-t).square().mean()
            opt.zero_grad();loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            if not torch.isfinite(grad): raise ValueError((i,grad))
            opt.step()
            if i in (1,50,100,200,400,600,800,steps):
                rows.append(dict(step=i,train=float(loss)*.02**2,gradient=float(grad),**evaluate(net,val)))
        torch.save(dict(model=net.state_dict(),kind=kind,seed=newseed,simple_seed=seed,steps=steps),path)
        pd.DataFrame(rows).to_csv(OUT/f"curve-{eid}.csv",index=False)
        cost.update(result=path.name,parameters=sum(v.numel() for v in net.parameters()))
        print(eid,rows[-1],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seeds",nargs="+",type=int,default=[271]);ap.add_argument("--steps",type=int,default=400);ap.add_argument("--kinds",nargs="+",default=list(KINDS))
    a=ap.parse_args()
    for seed in a.seeds:
        spec=simple(SEEDS[seed]);fit=dataset("fit",spec);val=dataset("validation",spec)
        for kind in a.kinds: train(kind,seed,a.steps,fit,val)
