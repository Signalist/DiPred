"""Independently refit mean-only and dynamic-only point-field controls."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import save
from acquire_poitiers import sha_file, write
from condition_issue import load_tangents
from episode_data import Support
from issue_history_response import ROOT, load_responses
from learn_response import CHECKPOINTS, OUT as ORIGINAL, Readout, design, forward, replay, scalar
from load_signal import measured_fold, source_provenance
from observed_attention import rows as physical_rows
from response_geometry import fields
from ridge_data import FOLDS, SCALE, fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding
from score_external import GZIP, METRICS
from train_prefix import configure
from train_ridge import schedule

OUT=ROOT/"point"
LOCK=OUT/"definition.json"
SEEDS=(7,42,109)
ARMS=("point_full","point_mean","point_dynamic","zero_native")
REFS=("point_mean","point_dynamic","zero_native","point_scalar","fixed_history","native","simple_refit","ordinary_ridge","empirical","fforma6")


def update(z,v,model,arm):
    d,a=forward(model,z,v)
    if arm=="point_mean":
        d=d.mean(2,keepdim=True).expand_as(d)
    if arm=="point_dynamic":
        d=d-d.mean(2,keepdim=True)
    return d,a


def fit(z,v,part,order,path,arm,seed):
    note=path/"receipt.json"
    if note.exists():
        p=read_json(note)
        assert p["binding"]==sha_file(LOCK) and read_json(path/"order.json")==order
        assert all(sha_file(path/k)==value for k,value in p["products"].items())
        return
    path.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model=Readout(z.shape[1]).cuda()
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=5e-4)
    stats=[]
    for step,inds in enumerate(order,1):
        d,a=update(z[inds],v[inds],model,arm)
        if step==1:
            assert d.abs().max()==0
        loss=((part.anchor[inds]+d-part.target[inds])/SCALE).square()
        optim.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        init=model[0].weight.grad.norm()
        optim.step()
        if step in (1,2) or step%20==0:
            stats.append(tuple(float(x) for x in (step,loss.mean(),grad,init,a.var(),d.square().mean(),
                         loss[:,:,:1].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean())))
        if step in CHECKPOINTS:
            save(model.state_dict(),path/f"step{step}.pt")
    assert np.isfinite(stats).all() and stats[1][3]>0
    with (path/"training.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(("step","mse","gradient","state_gradient","coeff_var","update_energy","first","early5","late5"))
        w.writerows(stats)
    write(path/"order.json",order)
    write(note,dict(binding=sha_file(LOCK),arm=arm,seed=seed,updates=len(order),params=sum(p.numel() for p in model.parameters()),
          draws=sum(len(a) for a in order),products={k.name:sha_file(k) for k in path.iterdir()}))


@torch.no_grad()
def score_at(z,v,folder,arm,step):
    proof=read_json(folder/"receipt.json")
    weight=folder/f"step{step}.pt"
    assert proof["binding"]==sha_file(LOCK) and proof["products"][weight.name]==sha_file(weight)
    m=Readout(z.shape[1]).cuda().eval()
    m.load_state_dict(torch.load(weight,map_location="cuda",weights_only=True))
    return update(z,v,m,arm)[0]


def summarize(raw):
    table=[]
    for (rate,step),x in pd.concat((raw,raw.assign(rate=0))).groupby(["rate","checkpoint"]):
        for seed,q in ((0,x),*x.groupby("seed")):
            for metric in METRICS:
                pivot=q.groupby(["group","file","arm"])[metric].mean().unstack()
                pivot["fixed_history"]=pivot.fixed_history
                for arm in ARMS[:3]:
                    for ref in REFS:
                        if arm!=ref:
                            table.append(dict(rate=rate,checkpoint=step,seed=seed,metric=metric,arm=arm,reference=ref,
                                              **boot(pivot[[arm,ref]],gain)))
    out=pd.DataFrame(table)
    out.to_csv(OUT/"paired.csv",index=False)
    print(out.query('rate==0 and checkpoint==320 and seed==0 and (metric=="mse" or metric=="dynamic")')
          .query('reference in ["point_mean","point_dynamic","fixed_history","point_scalar","zero_native"]')
          [["arm","metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    provenance=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"POINT_DECOMP.md"),source=source_provenance(),
                    assembler=sha_file(Path(__file__).with_name("learn_response.py")),history_fit=sha_file(ORIGINAL/"receipt.json"),
                    seeds=list(SEEDS),steps=list(CHECKPOINTS),arms=list(ARMS))
    if LOCK.exists():
        assert read_json(LOCK)==provenance
    else:
        write(LOCK,provenance)
    blob,y,prior=binding()
    hist,native=load_responses(),load_tangents()
    helper=Support()
    products=[]
    for fold,group in enumerate(FOLDS):
        ids=fold_arrays(blob["rows"],group)
        train,held=[measured_fold(blob,y,prior,fold,42,True,k) for k in ("fit","held")]
        panels=[]
        for batch,i in zip((train,held),ids):
            axes={k:hist[k][i].cuda() for k in ("strong_history","upstream_history")}
            panels.append(design(batch,fields(batch,native["fields"]["aligned"][i].cuda(),axes),helper))
        fit_input,held_input=panels
        coeff=scalar(fit_input["point_response"][1],train).float()
        limit=coeff.reshape(1,2,1,1,1,1)
        source_update=(held_input["point_response"][1]*limit).sum(1)
        for seed in SEEDS:
            order=schedule(list(range(len(train.rows))),seed)
            for arm in ARMS:
                key="zero_native" if arm=="zero_native" else "point_response"
                if seed!=42 or arm not in ("point_full","zero_native"):
                    fit(*fit_input[key],train,order,OUT/f"{fold}_{seed}_{arm}",arm,seed)
            refs={k:v.cpu() for k,v in held.competitors.items()}
            refs.update(native=held.native.cpu(),fixed_history=held.anchor.cpu(),
                        point_scalar=(held.anchor+source_update).cpu())
            for step in CHECKPOINTS:
                for arm in ARMS:
                    key="zero_native" if arm=="zero_native" else "point_response"
                    if seed==42 and arm in ("point_full","zero_native"):
                        delta=replay(ORIGINAL/f"fold{fold}_{key}",*held_input[key],step)
                    else:
                        delta=score_at(*held_input[key],OUT/f"{fold}_{seed}_{arm}",arm,step)
                    refs[arm]=(held.anchor+delta).cpu()
                products.extend(physical_rows(held,refs,seed,step))
        print("point fold",fold,"complete",flush=True)
    v=pd.DataFrame(products)
    key=["file","origin","rate","arm","seed","checkpoint"]
    assert not v.duplicated([*key,"lead"]).any() and v.groupby(key).lead.nunique().eq(20).all()
    v=v.assign(first=v.mse.where(v.lead.eq(1)),early5=v.mse.where(v.lead.le(5)),late5=v.mse.where(v.lead.ge(16)))
    v.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    summarize(v)
    completed={p.parent.name:sha_file(p) for p in OUT.glob("*/receipt.json")}
    assert len(completed)==30
    write(OUT/"receipt.json",dict(binding=sha_file(LOCK),rows=len(v),new_models=len(completed),reused_models=6,
          new_updates=len(completed)*CHECKPOINTS[-1],new_native_denoises=0,
          fits=completed,products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))


if __name__=="__main__":
    main()
