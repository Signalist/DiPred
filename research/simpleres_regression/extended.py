"""Historical 3D Simple with both training duration and origin coverage controlled."""
import json
import numpy as np
import pandas as pd
import torch
from research.corrector_simple_baseline.model import network
from research.structured_residual.core import Native, Corrector
from research.residual_20to20.data import roles,digest
from .data import OUT,CFG,make,save,base_data


def fit(data,val,native,design,seed,snapshots=(),kind="local"):
    trace=OUT/f"extended-{design}-{seed}.csv"
    weight=OUT/f"extended-{design}-{seed}.pt"
    if not snapshots and weight.exists() and trace.exists():
        return pd.read_csv(trace)
    h,b,y,_=data
    mu,sd=native.mean,native.std
    x,p=(h-mu)/sd,(b-mu)/sd
    r=(y-b)/.02
    hv,bv,yv,_=val
    xv,pv=(hv-mu)/sd,(bv-mu)/sd
    torch.manual_seed(seed)
    model=network("cuda") if kind=="local" else Corrector("C").cuda()
    if kind=="flat_common":
        torch.nn.init.zeros_(model.head[-1].weight)
        torch.nn.init.zeros_(model.head[-1].bias)
    def estimate(x,p):
        return model(x,p) if kind=="local" else model(x,x,p)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=1e-4)
    idx=np.random.default_rng(seed).choice(len(h),(8000,12),p=np.full(len(h),1/len(h)))
    indices=torch.as_tensor(idx,device="cuda")
    logs=[]
    best=float("inf")
    limit=max(snapshots) if snapshots else len(indices)
    for step,ids in enumerate(indices[:limit],1):
        opt.param_groups[0]["lr"]=.0015 if step<=400 else .00065 if step<=800 else .00025
        est=estimate(x[ids],p[ids])
        loss=(est-r[ids]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%100==0:
            with torch.no_grad():
                pred=.02*estimate(xv,pv)
                err=(pred-(yv-bv)).square().mean().item()
            logs.append(dict(seed=seed,design=design,step=step,selection_mse=err,batch_loss=loss.item()))
            if err<best:
                best=err
                if not snapshots:
                    torch.save(dict(model=model.state_dict(),mean=mu.cpu(),scale=sd.cpu(),kind=kind,
                                step=step,seed=seed,design=design),weight)
            if step in snapshots:
                torch.save(dict(model=model.state_dict(),mean=mu.cpu(),scale=sd.cpu(),kind=kind,
                                step=step,seed=seed,design=design),OUT/f"fixed-{design}-{seed}-{step}.pt")
    if snapshots:
        return pd.DataFrame(logs)
    print("extended",seed,design,best,flush=True)
    df=pd.DataFrame(logs)
    df.to_csv(trace,index=False)
    return df


def main():
    native=Native()
    val=base_data("selection")
    sparse=base_data("fit")
    dense=make("distributed",roles()["fit"],lambda r:np.linspace(0,r["frames"]-40,29).round().astype(int))
    panels={"sparse":sparse,"distributed":dense}
    pilot={k:float(fit(v,val,native,k,42).selection_mse.min()) for k,v in panels.items()}
    winner=min(pilot,key=pilot.get)
    for seed in CFG["seeds"][1:]:
        fit(panels[winner],val,native,winner,seed)
    save(OUT/"extended-lock.json",dict(design=winner,scores=pilot,
         rule="Secondary historical-budget replication. Seed42 selection minimum across 80 checks and two coverage designs, then two more seeds. No changes to primary.",
         weights={str(s):digest(OUT/f"extended-{winner}-{s}.pt") for s in CFG["seeds"]}))


if __name__=="__main__":
    main()
