"""Fit source-only directional coefficients at the measured oracle's resolution."""
import csv

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from load_signal import ROOT, measured_fold, source_provenance
from observed_attention import support_fields
from episode_data import Support
from native_opportunity import direction_space, extract, tiles
from ridge_data import FOLDS, SCALE
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding, feature_views
from score_external import GZIP, METRICS, measurements
from train_prefix import configure
from train_ridge import schedule

OUT=ROOT/"block_utility"
STEPS=240
SEED=42
ARMS=("native_supported","native_direct","history_supported")
COMPARE=(("native_supported","native_direct"),("native_supported","history_supported"),
         ("native_supported","source_scalar"),("native_direct","source_scalar"),
         ("native_supported","frozen_history"),("native_direct","frozen_history"),
         ("history_supported","frozen_history"),("source_scalar","frozen_history"))


def untiles(blocks):
    n,t,p,d=blocks.shape
    assert p==32 and d==128
    return blocks.reshape(n,t,4,8,8,8,2).permute(0,6,1,2,4,3,5).reshape(n,2,t,32,64)


def group_blocks(x):
    return x.reshape(len(x),5,4,4,8)


class LocalCoefficient(nn.Sequential):
    def __init__(self, inputs):
        last=nn.Conv3d(12,1,1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        super().__init__(nn.Conv3d(inputs,12,1),nn.SiLU(),last,nn.Tanh())


@torch.no_grad()
def tensors(batch,helper):
    n=len(batch.rows)
    units=torch.tensor([r["rate"] for r in batch.rows],device=batch.observed.device)
    basis=direction_space(tiles((batch.upstream-batch.anchor).double()),tiles((batch.strict-batch.anchor).double()))
    e=tiles((batch.target-batch.anchor).double())
    assert torch.equal(untiles(e), (batch.target-batch.anchor).double())
    features=feature_views(batch.observed,batch.anchor,batch.strict,batch.native,units)
    kv, response=support_fields(batch.observed,helper)
    descriptors=F.avg_pool3d(kv,(4,4,4)).reshape(n,-1,4,8).unsqueeze(2).expand(-1,-1,5,-1,-1)
    pooled=F.avg_pool3d(response,(1,4,4)).reshape(n,-1,4,8).unsqueeze(2).expand(-1,-1,5,-1,-1).contiguous()
    result={}
    for arm in ARMS:
        history=arm=="history_supported"
        candidate=batch.competitors["persistence"] if history else batch.native
        d=extract(tiles((candidate-batch.anchor).double()),basis)
        avg=F.avg_pool3d(features["zero_native" if history else "raw"],(4,4,4))
        summary=group_blocks(d.square().mean(-1)).mean(2).sqrt().float().unsqueeze(1) / SCALE
        past=torch.zeros_like(pooled) if arm=="native_direct" else pooled
        z=torch.cat((avg,descriptors,past,summary),1).contiguous()
        dot=group_blocks((e*d).mean(-1)).mean(2).float()
        energy=group_blocks(d.square().mean(-1)).mean(2).float()
        assert z.shape[2:]==(5,4,8) and dot.shape==energy.shape
        result[arm]=(z,dot,energy,untiles(d).float())
    return result


def weighted_scalar(batch,data):
    _,dot,energy,_=data["native_direct"]
    names=[r["file"] for r in batch.rows]
    w=dot.new_tensor([1/names.count(v) for v in names])
    a=((dot.mean((1,2,3))*w).sum()/(energy.mean((1,2,3))*w).sum().clamp_min(1e-12)).clamp(-1,1)
    return a.item()


def learn(values, order, where, definition):
    z,power,energy,_=values
    where.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    model=LocalCoefficient(z.shape[1]).cuda()
    weight=where/"head.pt"
    if (where/"receipt.json").exists():
        proof=read_json(where/"receipt.json")
        assert proof["definition"]==sha_file(definition) and proof["weights"]==sha_file(weight)
        model.load_state_dict(torch.load(weight,map_location="cuda",weights_only=True))
        return model.eval()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=5e-4)
    logs=[]
    for step, chosen in enumerate(order[:STEPS],1):
        coef=model(z[chosen]).squeeze(1)
        if step==1:
            assert coef.abs().max()==0
        net=(2*coef*power[chosen]-coef.square()*energy[chosen]).mean()
        optimizer.zero_grad(set_to_none=True)
        (-net/SCALE**2).backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),1).item()
        optimizer.step()
        if step in (1,2) or step%20==0:
            logs.append((step,net.item(),grad,coef.std().item(),coef.mean().item()))
    assert np.isfinite(logs).all() and logs[0][2]>0
    torch.save(model.state_dict(),weight)
    log=where/"train.csv"
    with log.open("w") as f:
        t=csv.writer(f)
        t.writerow(("step","physical_net_gain","gradient","coefficient_std","coefficient_mean"))
        t.writerows(logs)
    write(where/"order.json",order[:STEPS])
    write(where/"receipt.json",dict(weights=sha_file(weight),logs=sha_file(log),params=sum(p.numel() for p in model.parameters()),
                                   updates=STEPS,order=sha_file(where/"order.json"),definition=sha_file(definition)))
    return model.eval()


@torch.no_grad()
def evaluate(held,data,score,scalar):
    raw=[]
    preds={k:v.cpu() for k,v in held.competitors.items()}
    preds.update(frozen_history=held.anchor.cpu(),native=held.native.cpu())
    for arm in (*ARMS,"source_scalar"):
        fixed=arm=="source_scalar"
        z,_,_,delta=data["native_direct" if fixed else arm]
        a=torch.full((len(z),1,5,4,8),scalar,device=z.device) if fixed else score[arm](z)
        a=a.repeat_interleave(4,dim=2).repeat_interleave(8,dim=3).repeat_interleave(8,dim=4)
        preds[arm]=(held.anchor+a*delta).cpu()
    for arm,forecast in preds.items():
        lead=measurements(held.rows,arm,SEED,forecast,held.target.cpu(),held.mask.cpu())
        for j,row in enumerate(lead):
            row["rate"]=held.rows[j//20]["rate"]
        raw.extend(lead)
    return raw


def summary(raw):
    out=[]
    for rate,x in ((0,raw),*raw.groupby("rate")):
        for metric in METRICS:
            wide=x.groupby(["group","file","arm"])[metric].mean().unstack()
            assert len(wide)==16
            for a,b in COMPARE:
                out.append(dict(rate=rate,metric=metric,arm=a,reference=b,**boot(wide[[a,b]],gain)))
    return pd.DataFrame(out)


def main():
    configure()
    blob,y,frozen=binding()
    helper=Support()
    OUT.mkdir(exist_ok=True)
    definition=OUT/"definition.json"
    value=dict(code=sha_file(__file__),oracle=sha_file(ROOT/"opportunity"/"receipt.json"),source=source_provenance(),
               protocol=sha_file(ROOT/"ACTION_PROTOCOL.md"),support=sha_file(ROOT/"observed_attention.py"),seed=SEED,
               updates=STEPS,new_denoises=0)
    if definition.exists():
        assert read_json(definition)==value
    else:
        write(definition,value)
    raw,scalars,runs=[],{},{}
    for fold in range(len(FOLDS)):
        train=measured_fold(blob,y,frozen,fold,SEED,True,"fit")
        held=measured_fold(blob,y,frozen,fold,SEED,True,"held")
        data=tensors(train,helper)
        scalar=weighted_scalar(train,data)
        scalars[str(fold)]=scalar
        order=schedule(list(range(len(train.rows))),SEED)
        fitted={}
        for arm in ARMS:
            folder=OUT/f"fold{fold}_{arm}"
            fitted[arm]=learn(data[arm],order,folder,definition)
            runs[folder.name]=sha_file(folder/"receipt.json")
        raw+=evaluate(held,tensors(held,helper),fitted,scalar)
        print("Fold",fold,"completed",flush=True)
    raw=pd.DataFrame(raw)
    keys=["file","origin","rate","arm"]
    assert not raw.duplicated([*keys,"lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    raw=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                   late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    out=summary(raw)
    out.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(definition=sha_file(definition),runs=runs,source_scalars=scalars,rows=len(raw),
                                  products={v.name:sha_file(v) for v in OUT.glob("*.csv*")}))
    print(out.query('rate==0 and metric=="mse"')[["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
