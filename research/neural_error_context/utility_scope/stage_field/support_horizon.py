"""Predict true final-forecast utility from longer observed-only support residuals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from stage_addition import overlay
from stage_data import HERE,TRAIN,VALID,CACHE,device,bundle,prepare,file_hash
from differential_data import Support
from fit_operating import KEYS,STRATUM,meta as registered_meta,sampling

ARMS=("raw","early4","late4","all12")
OUT=HERE/"horizon"


def power(a):
    return a.square().flatten(1).mean(1)


def relative(x,delta):
    dif=x.diff(dim=2)
    spread=power(x-x.mean(2,keepdim=True)).clamp_min(1e-12)
    den=spread.sqrt()[:,None,None,None,None]
    descriptors=[spread.log(),power(dif).clamp_min(1e-12).log(),
                 power((x[:,:,-1]-x[:,:,0])/den[:,:,0]).clamp_min(1e-12).log(),
                 power(delta/den).clamp_min(1e-12).log(),
                 power(delta[:,:,:5]/den).clamp_min(1e-12).log(),
                 power(delta[:,:,-5:]/den).clamp_min(1e-12).log(),
                 power((x[:,:,-4:]-x[:,:,-8:-4])/den).clamp_min(1e-12).log()]
    return torch.stack(descriptors,1),den


def cues(e,contr):
    r=e.flatten(2)
    k=contr.flatten(2)
    variance=r.square().mean(-1)
    shift=r.mean(-1)
    # Within-channel sign, energy and alignment make fixed-dimension episode summaries.
    align=(r*k).mean(-1)
    weight=(variance*k.square().mean(-1)).clamp_min(1e-16).sqrt()
    difference=e.diff(dim=2).square().flatten(2).mean(-1)
    return torch.cat((variance.clamp_min(1e-10).log(),shift.asinh(),
                      (align/weight).clamp(-1,1),difference.clamp_min(1e-10).log()),1)


@torch.inference_mode()
def pack(role):
    history,actual=prepare(role)
    _,point=overlay(role)
    lock={p.name:file_hash(p) for p in (Path(__file__),HERE/f"{role}_identity.json",
                             HERE/f"additive/{role}_center_identity.json")}
    token=hashlib.sha256(json.dumps(lock,sort_keys=True).encode()).hexdigest()[:18]
    cache=CACHE/f"horizon_{role}_{token}.pt"
    if cache.exists():
        result=torch.load(cache,map_location="cpu")
        assert result["identity"]==lock
        return result
    s=Support()
    x,_,y=bundle(role)["data"]
    assert torch.equal(y,history["y"])
    records=[]
    for i in range(0,len(x),12):
        sl=slice(i,i+12)
        a,t,H,F=[q[sl].cuda() for q in (x,y,actual["center"],point["center"])]
        difference=F-H
        base,scale=relative(a,difference)
        prefix=a[:,:,:8].contiguous()
        p1=s.ff(prefix)[:,:,:12]
        p2=s.transition(prefix,12)
        gold=a[:,:,8:20]
        first=(gold-p1)/scale
        second=(gold-p2)/scale
        other=(p2-p1)/scale
        e=(t-H)
        parent=[]
        for l,fs,n in (("raw",None,0),("early4",slice(0,4),4),("late4",slice(8,12),4),("all12",slice(None),12)):
            if fs is None:
                g=(gold-prefix[:,:,-1:])/scale
                recent=(gold-gold.mean(2,True))/scale
                segment=torch.cat((cues(g,other),cues(recent,other)),1)
            else:
                segment=torch.cat((cues(first[:,:,fs],other[:,:,fs]),cues(second[:,:,fs],-other[:,:,fs])),1)
            parent.append(torch.cat((base,segment),1))
        moments=torch.stack((e.square(),e*difference,difference.square()),1).mean((2,4,5))
        dynamic=lambda q:q-q.mean(2,True)
        g,k=dynamic(e),dynamic(difference)
        changed=torch.stack((g.square(),g*k,k.square()),1).mean((2,4,5))
        records.append((torch.stack(parent,1).cpu(),moments.cpu(),changed.cpu()))
    features,mse,fluct=[torch.cat(v) for v in zip(*records)]
    result=dict(features=features,mse=mse,dynamic=fluct,meta=actual["meta"],identity=lock)
    torch.save(result,cache)
    (OUT/f"{role}_identity.json").write_text(json.dumps(dict(identity=lock,
                    cache=cache.name,sha=file_hash(cache),windows=len(x)),indent=2)+"\n")
    print(role,len(x),flush=True)
    return result


def join(data,roles,k):
    return torch.cat([data[r][k] for r in roles])


def full(moment,weight):
    return moment[:,0]-2*weight[:,None]*moment[:,1]+weight[:,None].square()*moment[:,2]


def criterion(rows,value,baseline):
    scored=rows.assign(e=value,b=baseline).groupby(STRATUM+["file"])[["e","b"]].mean().groupby(level=[0,1,2]).mean()
    return float(np.log(scored.e/scored.b).mean())


def bound_cache(role):
    receipt=json.loads((OUT/f"{role}_identity.json").read_text())
    p=CACHE/receipt["cache"]
    assert file_hash(p)==receipt["sha"]
    data=torch.load(p,map_location="cpu")
    assert data["identity"]==receipt["identity"]
    return data


def run(interior=False,seed=42):
    output=HERE/"horizon_interior"/str(seed) if interior else OUT
    output.mkdir(exist_ok=True,parents=True)
    device()
    data={r:(bound_cache(r) if interior else pack(r)) for r in TRAIN+VALID}
    train,valid=[registered_meta(r,data) for r in (TRAIN,VALID)]
    tr,va=[join(data,r,"features") for r in (TRAIN,VALID)]
    m,n=[join(data,r,"mse") for r in (TRAIN,VALID)]
    d=join(data,VALID,"dynamic")
    raw=n[:,0].mean(1).numpy()
    weights,scale=sampling(train,m[:,0].mean(1).numpy())
    scale=torch.as_tensor(scale,dtype=torch.float32)
    gain=weights/scale.numpy()
    nums=m.mean(2).numpy()
    const=float(np.clip((nums[:,1]*gain).sum()/(nums[:,2]*gain).sum(),0,1))
    variants={"fixed_history":torch.zeros(len(valid)), "fixed_native_query":torch.ones(len(valid)),
              "training_constant":torch.full((len(valid),),const)}
    for j,name in enumerate(ARMS):
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        mo=nn.Sequential(nn.Linear(tr.shape[-1],24),nn.SiLU(),nn.Linear(24,24),nn.SiLU(),nn.Linear(24,1))
        nn.init.zeros_(mo[-1].weight)
        initial=.5 if interior else const
        nn.init.constant_(mo[-1].bias,float(np.log(np.clip(initial,1e-4,.9999)/np.clip(1-initial,1e-4,.9999))))
        x,z=tr[:,j],va[:,j]
        mean=x.mean(0)
        sd=x.std(0,unbiased=False).clamp_min(1e-6)
        x=(x-mean)/sd
        z=(z-mean)/sd
        opt=torch.optim.AdamW(mo.parameters(),lr=.001)
        curves=[]
        best=float("inf")
        for s in range(901):
            rec=dict(step=s)
            if s%150==0:
                with torch.no_grad():
                    accepted=mo(z).sigmoid().flatten()
                    mse=full(n,accepted).mean(1).numpy()
                    value=criterion(valid,mse,raw)
                    rec["validation"]=value
                    if value<best:
                        best=value
                        variants[name]=accepted.clone()
                        torch.save(dict(weights=mo.state_dict(),mean=mean,sd=sd,quality=value,step=s,
                                   arm=name,seed=seed,budget=900,constant=const,initial=initial),output/f"{name}.pt")
            if s<900:
                idx=rng.choice(len(train),size=32,p=weights,replace=True)
                pred=mo(x[idx]).sigmoid().flatten()
                loss=(full(m[idx],pred).mean(1)/scale[idx]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                rec["loss"]=float(loss)
            curves.append(rec)
        pd.DataFrame(curves).to_csv(output/f"{name}_training.csv",index=False)
        print(name,best,flush=True)
    scores=[]
    wins=[]
    for a,coef in variants.items():
        w=full(n,coef).numpy();fl=full(d,coef).numpy()
        frame=valid.loc[valid.index.repeat(20),KEYS].reset_index(drop=True)
        frame["lead"]=np.tile(np.arange(1,21),len(valid))
        frame["mse"]=w.flatten()
        frame["dynamic"]=fl.flatten()
        frame["arm"]=a
        scores.append(frame)
        wins.append(valid[KEYS].assign(arm=a,alpha=coef.numpy()))
    out=pd.concat(scores,ignore_index=True)
    out.to_csv(output/"physical_leads.csv.gz",index=False)
    f=out.groupby(STRATUM+["arm","file"])[["mse","dynamic"]].mean()
    f.to_csv(output/"files.csv")
    f.groupby(level=STRATUM+["arm"]).mean().to_csv(output/"domains.csv")
    pd.concat(wins).to_csv(output/"coefficients.csv.gz",index=False)
    (output/"receipt.json").write_text(json.dumps(dict(constant=const,initial=initial,step=900,seed=seed,code=file_hash(Path(__file__)),
            names=ARMS,scope={r:file_hash(OUT/f"{r}_identity.json") for r in data}),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--interior",action="store_true")
    p.add_argument("--seeds",type=int,nargs="+",default=[42])
    a=p.parse_args()
    for seed in a.seeds:
        if not a.interior and seed!=42:
            raise ValueError("Use the separate sensitivity output for additional seeds")
        run(a.interior,seed)
