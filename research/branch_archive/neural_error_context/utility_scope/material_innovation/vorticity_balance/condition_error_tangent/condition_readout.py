"""Fit a physical field readout with matched observed-condition probes."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire import fingerprint,save
from acquire_poitiers import sha_file,write
from condition_issue import RECEIPT,ROOT,load_tangents,normalize
from episode_data import Support
from load_signal import measured_fold,source_provenance
from observed_attention import AttendedResidual, rows as measure_rows,support_fields
from ridge_data import FOLDS,SCALE,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from scale_screen import binding,feature_views
from score_external import GZIP,METRICS
from train_prefix import configure
from train_ridge import schedule

ARMS=("aligned","mistimed","motion","point_change","zero_native")
STEPS=(160,320)
MODELS=ROOT/"fit"
LOCK=ROOT/"readout_definition.json"
PAIRS=tuple(("aligned",x) for x in ("mistimed","motion","point_change","zero_native","frozen_history","ordinary_ridge",
                                   "prior_final","simple_refit","empirical","fforma6"))


class ConditionReadout(AttendedResidual):
    def __init__(self):
        super().__init__()
        self.initial=nn.Conv3d(20,self.initial.out_channels,3,padding=1)


def change(x,field):
    return torch.cat((field[:,:,:1]-x[:,:,-1:],field.diff(dim=2)),2)


def ready(batch,direction,mode,bank):
    x=batch.observed.contiguous()
    if mode=="zero_native":
        b=batch.strict
        cue=change(x,b)
    else:
        b=batch.native
        cue=change(x,b) if mode=="point_change" else direction
    assert cue is not None and cue.shape==x.shape
    rate=torch.tensor([r["rate"] for r in batch.rows],device=x.device)
    common=feature_views(x,batch.anchor,batch.strict,b,rate)["zero_native" if mode=="zero_native" else "raw"]
    z=(F.avg_pool3d(normalize(cue),(1,2,2))/SCALE).asinh()
    return torch.cat((common,z),1),*bank


def checkpoint(seed,fold,arm):
    return MODELS/f"{seed}_{fold}_{arm}"


def train(inputs,base,y,order,seed,where):
    where.mkdir(parents=True,exist_ok=True)
    note=where/"receipt.json"
    if note.exists():
        proof=read_json(note)
        assert proof["binding"]==sha_file(LOCK) and read_json(where/"order.json")==order
        return
    write(where/"order.json",order)
    torch.manual_seed(seed)
    model=ConditionReadout().cuda()
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    stats=[]
    products={}
    for j,ids in enumerate(order,1):
        delta,state=model(*(a[ids] for a in inputs))
        err=((base[ids]+delta-y[ids])/SCALE).square()
        loss=err.mean()
        if j==1:
            assert delta.abs().max()==0
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1).item()
        hint=model.initial.weight.grad[:,-2:].norm().item()
        optim.step()
        if j in (1,2) or j%20==0:
            stats.append((j,loss.item(),grad,hint,delta.square().mean().item(),state.var().item(),
                          err[:,:,:5].mean().item(),err[:,:,15:].mean().item()))
        if j in STEPS:
            leaf=where/f"step{j}.pt"
            save(model.state_dict(),leaf)
            products[leaf.name]=sha_file(leaf)
    assert np.isfinite(stats).all() and stats[1][2]>0 and stats[1][3]>0
    with (where/"training.csv").open("w") as f:
        table=csv.writer(f)
        table.writerow(("step","scaled_mse","gradient","condition_input_gradient","correction_m_s2",
                        "state_variance","scaled_first5","scaled_last5"))
        table.writerows(stats)
    products["training.csv"]=sha_file(where/"training.csv")
    write(note,dict(binding=sha_file(LOCK),products=products,steps=STEPS[-1],
                    params=sum(a.numel() for a in model.parameters()),order=sha_file(where/"order.json")))


@torch.no_grad()
def forecast(inputs,base,model_folder,step):
    record=read_json(model_folder/"receipt.json")
    path=model_folder/f"step{step}.pt"
    assert record["binding"]==sha_file(LOCK) and record["products"][path.name]==sha_file(path)
    model=ConditionReadout().cuda().eval()
    model.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
    output=(base+model(*inputs)[0]).cpu()
    assert output.isfinite().all()
    return output


def load_panels(blob,y,frozen,helper,cache):
    panels=[]
    for fold,group in enumerate(FOLDS):
        i,j=fold_arrays(blob["rows"],group)
        pair=[]
        for ix,part in ((i,"fit"),(j,"held")):
            batch=measured_fold(blob,y,frozen,fold,42,True,part)
            assert batch.rows==[cache["rows"][k] for k in ix]
            local=support_fields(batch.observed,helper)
            data={}
            for arm in ARMS:
                response=cache["fields"][arm][ix].cuda() if arm in cache["fields"] else None
                data[arm]=ready(batch,response,arm,local)
            pair.append((batch,data))
        panels.append(pair)
    return panels


def summarize(raw):
    result=[]
    for rate,p in ((0,raw),*raw.groupby("rate")):
        for step,s in p.groupby("checkpoint"):
            for seed,d in ((0,s),*s.groupby("seed")):
                for metric in METRICS:
                    wide=d.groupby(["group","file","arm"])[metric].mean().unstack()
                    assert len(wide)==16
                    for a,b in PAIRS:
                        values=wide[[a,b]]
                        result.append(dict(rate=rate,checkpoint=step,seed=seed,metric=metric,arm=a,reference=b,
                                             **boot(values,gain),wins=int(values[a].lt(values[b]).sum())))
    return pd.DataFrame(result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(7,42,109),action="append")
    args=p.parse_args()
    seeds=sorted(set(args.seed or [42]))
    configure()
    torch.set_num_threads(4)
    source=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),issue=sha_file(RECEIPT),
                geometry=sha_file(ROOT/"geometry"/"receipt.json"),history=source_provenance(),
                fit_arms=list(ARMS),steps=list(STEPS),new_denoises=0)
    if LOCK.exists():
        assert read_json(LOCK)==source
    else:
        write(LOCK,source)
    blob,y,frozen=binding()
    tape=load_tangents()
    assert tape["rows"]==blob["rows"] and [fingerprint(z) for z in blob["x"]]==tape["observations"]
    helper=Support()
    panels=load_panels(blob,y,frozen,helper,tape)
    leads=[]
    for seed in seeds:
        for fold,((source,train_data),(held,held_data)) in enumerate(panels):
            order=schedule(list(range(len(source.rows))),seed)
            for arm in ARMS:
                train(train_data[arm],source.anchor,source.target,order,seed,checkpoint(seed,fold,arm))
                print(seed,fold,arm,"fit",flush=True)
            for step in STEPS:
                fields={arm:forecast(held_data[arm],held.anchor,checkpoint(seed,fold,arm),step) for arm in ARMS}
                fields.update({k:v.cpu() for k,v in held.competitors.items()})
                fields.update(native=held.native.cpu(),frozen_history=held.anchor.cpu())
                leads+=measure_rows(held,fields,seed,step)
    table=pd.DataFrame(leads)
    key=["file","origin","rate","checkpoint","seed","arm"]
    assert not table.duplicated([*key,"lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table=table.assign(first=table.mse.where(table.lead.eq(1)),early5=table.mse.where(table.lead.le(5)),
                       late5=table.mse.where(table.lead.ge(16)))
    out=ROOT/("scores" if len(seeds)>1 else f"screen_{seeds[0]}")
    out.mkdir(exist_ok=True)
    table.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    results=summarize(table)
    results.to_csv(out/"paired.csv",index=False)
    write(out/"receipt.json",dict(lock=sha_file(LOCK),seeds=seeds,new_denoises=0,rows=len(table),
         products={x.name:sha_file(x) for x in out.glob("*.csv*")}))
    print(results.query('rate==0 and checkpoint==320 and seed==0 and (metric=="mse" or metric=="dynamic")')
          [["metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
