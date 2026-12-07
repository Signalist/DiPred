"""Compare physical and nominal support on fully paired, original-file held out flows."""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire import save
from acquire_poitiers import sha_file,write
from clock_model import ClockReadout
from fit_smoother import pattern
from issue_centres import OUTPUT as ISSUED
from observed_attention import rows as measure
from physical_data import load
from physical_inputs import ARMS
from ridge_data import FOLDS,SCALE,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_external import GZIP,METRICS
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"fit"
LOCK=ROOT/"fit_definition.json"
SEED=42
SEEDS=(42,7,109)
STEPS=(160,320)
REFS=(*ARMS[1:],"frozen_base","zero_native_total","native","simple_refit","strong_direct","ordinary_ridge","empirical",
      "fforma6","full","strict_full","fit_blend")


def train(inputs,base,y,order,folder,seed):
    folder.mkdir(exist_ok=True)
    note=folder/"receipt.json"
    if note.exists():
        proof=read_json(note)
        assert proof["lock"]==sha_file(LOCK) and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==v for k,v in proof["products"].items())
        return
    torch.manual_seed(seed)
    m=ClockReadout().cuda()
    optimizer=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=1e-4)
    log=[]
    for step,ix in enumerate(order,1):
        d,state,w=m(*(t[ix] for t in inputs))
        if step==1:
            assert d.abs().max()==0
        error=((base[ix]+d-y[ix])/SCALE).square()
        optimizer.zero_grad(set_to_none=True)
        error.mean().backward()
        grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1).item()
        value=m.value.weight.grad.norm().item()
        clock=m.timing[0].weight.grad.norm().item()
        optimizer.step()
        if step in (1,2) or step%20==0:
            log.append((step,error.mean().item(),error[:,:,:1].mean().item(),error[:,:,:5].mean().item(),
                        error[:,:,-5:].mean().item(),grad,value,clock,state.var().item(),d.square().mean().item(),
                        (-w*w.clamp_min(1e-12).log()).sum(2).mean().item()))
        if step in STEPS:
            save(m.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(log).all() and log[1][6]>0 and log[1][7]>0
    with (folder/"training.csv").open("w") as f:
        c=csv.writer(f)
        c.writerow(("step","mse","first","early5","late5","grad","value_grad","clock_grad","state_variance",
                    "energy","time_attention_entropy"))
        c.writerows(log)
    write(folder/"order.json",order)
    write(note,dict(lock=sha_file(LOCK),steps=len(order),params=sum(p.numel() for p in m.parameters()),
                    examples=sum(len(x) for x in order),products={p.name:sha_file(p) for p in folder.iterdir()}))


@torch.no_grad()
def predict(inputs,folder,step):
    p=folder/f"step{step}.pt"
    proof=read_json(folder/"receipt.json")
    assert proof["lock"]==sha_file(LOCK) and proof["products"][p.name]==sha_file(p)
    m=ClockReadout().cuda().eval()
    m.load_state_dict(torch.load(p,map_location="cuda",weights_only=True))
    delta=m(*inputs)[0]
    assert delta.mean(2).abs().max()<1e-7 and delta.isfinite().all()
    return delta.cpu()


def pack_by_modality(panels,split,arm):
    def read(key):
        return torch.cat([key(b)[split[k]] for k,b in panels.items()])
    q=tuple(read(lambda b:b.inputs[arm][i]) for i in range(5))
    return q,read(lambda b:b.base),read(lambda b:b.y)


def summaries(raw,out):
    shared=raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0)) | (raw.rate.eq(2)&raw.lead.le(10))].copy()
    shared["physical_lead"]=np.where(shared.rate.eq(1),shared.lead//2,shared.lead)
    keys=["modality","file","boundary","checkpoint","seed","arm","physical_lead"]
    assert shared.groupby(keys).rate.nunique().eq(2).all()
    shared.to_csv(out/"shared_leads.csv.gz",index=False,compression=GZIP)
    report=[]
    for scope,combined,metrics in (("all",raw,METRICS),("shared",shared,("mse",))):
        for (domain,rate,step),q in pd.concat((combined,combined.assign(rate=0))).groupby(["modality","rate","checkpoint"]):
            for seed,p in ((0,q),*q.groupby("seed")):
                for metric in metrics:
                    file=p.groupby(["file","group","arm"])[metric].mean().unstack()
                    assert len(file)==16
                    for arm in ("physical","frozen_base"):
                        for ref in REFS:
                            if arm!=ref:
                                report.append(dict(scope=scope,domain=domain,rate=rate,checkpoint=step,seed=seed,metric=metric,
                                                   arm=arm, reference=ref,**boot(file[[arm,ref]],gain)))
    result=pd.DataFrame(report)
    result.to_csv(out/"paired.csv",index=False)
    print(result.query('rate==0 and checkpoint==320 and seed==0 and (metric=="mse" or metric=="dynamic") and arm=="physical"')
          .query('reference in ["frame","mistimed","motion","zero_native","frozen_base","full"]')
          [["scope","domain","metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)
    return len(shared)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,action="append")
    args=p.parse_args()
    seeds=args.seed or [SEED]
    out=OUT/("screen" if seeds==[SEED] else "multi")
    out.mkdir(parents=True,exist_ok=True)
    configure()
    torch.set_num_threads(4)
    panels,proof,checks=load()
    definition=dict(code=sha_file(__file__),model=sha_file(ROOT/"clock_model.py"),data=sha_file(ROOT/"physical_data.py"),
                    representation=sha_file(ROOT/"physical_inputs.py"),protocol=sha_file(ROOT/"PROTOCOL.md"),
                    input_issue=sha_file(ISSUED),references=proof,checks=checks,folds=[list(f) for f in FOLDS],arms=list(ARMS),steps=list(STEPS))
    if LOCK.exists():
        assert read_json(LOCK)==definition
    else:
        write(LOCK,definition)
    raw=[]
    for fold,group in enumerate(FOLDS):
        splits={k:fold_arrays(b.rows,group) for k,b in panels.items()}
        source={k:v[0] for k,v in splits.items()}
        for seed in seeds:
            order=pattern(tuple(len(a) for a in source.values()),seed,"mixed")
            for arm in ARMS:
                inp,base,y=pack_by_modality(panels,source,arm)
                train(inp,base,y,order,out/f"{fold}_{seed}_{arm}",seed)
            for domain,b in panels.items():
                indices=splits[domain][1]
                t=b.y[indices].cpu()
                test=SimpleNamespace(rows=[b.rows[i] for i in indices],target=t,mask=torch.ones_like(t[:,0],dtype=torch.bool))
                for step in STEPS:
                    predictions={k:v[indices] for k,v in b.refs.items()}
                    for arm in ARMS:
                        inc=predict(tuple(t[indices] for t in b.inputs[arm]),out/f"{fold}_{seed}_{arm}",step)
                        predictions[arm]=b.base[indices].cpu()+inc
                        if arm=="zero_native":
                            predictions["zero_native_total"]=b.zero[indices].cpu()+inc
                    raw.extend(dict(r,modality=domain,boundary=test.rows[j//20%len(indices)]["boundary"])
                                for j,r in enumerate(measure(test,predictions,seed,step)))
        print("reynolds fold",fold,"scored",flush=True)
    scores=pd.DataFrame(raw)
    names=["modality","file","origin","rate","checkpoint","seed","arm"]
    assert not scores.duplicated([*names,"lead"]).any() and scores.groupby(names).lead.nunique().eq(20).all()
    scores=scores.assign(first=scores.mse.where(scores.lead.eq(1)),early5=scores.mse.where(scores.lead.le(5)),
                         late5=scores.mse.where(scores.lead.ge(16)))
    scores.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    shared=summaries(scores,out)
    counted={p.parent.name:sha_file(p) for p in out.glob("*/receipt.json")}
    write(out/"receipt.json",dict(lock=sha_file(LOCK),seeds=seeds,rows=len(scores),shared_leads=shared,models=len(counted),
          updates=len(counted)*STEPS[-1],new_denoises=0,fits=counted,products={p.name:sha_file(p) for p in out.glob("*.csv*")}))


if __name__=="__main__":
    main()
