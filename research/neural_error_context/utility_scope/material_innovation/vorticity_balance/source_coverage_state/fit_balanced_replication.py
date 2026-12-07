"""Replicate the weighted source fits and separate explicit from total Native utility."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from clean_direct import issue
from coverage_data import Banks,Orders,PLAN
from episode_data import Support
import fit_coverage as core
from fit_balanced_loss import OUT as BASELINE
from fit_isolated_first import IsolatedState,OUT as ISOLATED,SPEC as ISOLATED_SPEC,prior_inputs
from fit_rotating import model_input
from prepare_coverage import CACHE,ROOT
from ridge_data import SCALE
from rotating_model import PAIRS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"replication_fit"
SPEC=ROOT/"replication_definition.json"
SEEDS=(42,7,109)
CONFIGS={"prior_plain":("prior_final","native",False),"prior_balanced":("prior_final","native",True),
         "prior_history_query":("prior_final","history",True),"history_plain":("fixed_H","history",False),
         "history_balanced":("fixed_H","history",True)}


@torch.no_grad()
def history_inputs(data,definition):
    path=CACHE/"balanced_replication_history.pt"
    stamp=path.with_suffix(".json")
    if stamp.exists():
        check=read_json(stamp)
        assert check==dict(definition=definition,weights=sha_file(path))
        return torch.load(path,map_location="cpu",weights_only=False)
    helper=Support()
    result={}
    for anchor in ("prior_final","fixed_H"):
        splits={}
        for split,pack in data.panels.items():
            table,fields,archive=pack
            point=archive[anchor]
            proxy=issue(pack,core.PURE)
            features=[]
            for i in range(0,len(table),8):
                rows=slice(i,i+8)
                rates=torch.as_tensor(table.iloc[rows].rate.to_numpy(),device="cuda")
                legal=proxy[rows].cuda()
                q=model_input(fields["x"][rows].cuda(),point[rows].cuda(),legal,legal,rates,helper)
                assert not q[0][:,-2:].count_nonzero()
                features.append(tuple(v.cpu() for v in q))
            splits[split]=dict(query={core.BASE:tuple(torch.cat(group) for group in zip(*features))},native_direct=point)
        result[anchor]=splits
    tmp=path.with_suffix(".part")
    torch.save(result,tmp)
    tmp.replace(path)
    write(stamp,dict(definition=definition,weights=sha_file(path)))
    return result


def weights(train,anchor):
    table,fields,refs=train
    with torch.no_grad():
        data=table.assign(mse=(fields["y"]-refs[anchor]).square().mean((1,2,3,4)).numpy())
    source_mse=data.groupby(["domain","file"]).mse.mean().groupby(level=0).mean()
    assert source_mse.gt(0).all()
    return source_mse


def fit(bank,target,order,sample,folder,seed):
    folder.mkdir(exist_ok=True,parents=True)
    stamp=folder/"receipt.json"
    if stamp.exists():
        existing=read_json(stamp)
        assert existing["binding"]==sha_file(SPEC) and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==s for k,s in existing["products"].items())
        return 0
    torch.manual_seed(seed)
    m=IsolatedState().cuda()
    optimizer=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=1e-4)
    log=[]
    for step,indices in enumerate(order,1):
        features,base,truth=core.choose(bank,"parallel",indices,target)
        d,z,_,_=m(*features,"parallel")
        if step==1:
            assert not d.count_nonzero()
        e=((base+d-truth)/SCALE).square()
        physical=e.mean()
        obj=physical if sample is None else (e.mean((1,2,3,4))*sample[indices].cuda()).mean()
        optimizer.zero_grad(set_to_none=True)
        obj.backward()
        g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        p=m.dynamics.weight.grad
        if step==2:
            assert min(p[:PAIRS].norm(),p[PAIRS:].norm(),m.initial.weight.grad.norm())>0.
        optimizer.step()
        log.append([float(v) for v in (step,obj,physical,e[:,:,:1].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),
                                       g,p[:PAIRS].norm(),p[PAIRS:].norm(),z.var(),d.square().mean())])
        if step in core.STEPS:
            torch.save(m.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(log).all()
    cols=["step","weighted_mse","scaled_mse","first","early5","late5","gradient","phase_gradient",
          "decay_gradient","state_var","increment_energy"]
    pd.DataFrame(log,columns=cols).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(stamp,dict(binding=sha_file(SPEC),updates=len(order),parameters=sum(p.numel() for p in m.parameters()),
                     products={p.name:sha_file(p) for p in folder.iterdir() if p.name!=stamp.name}))
    return len(order)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    source=ROOT/"coverage_source.json"
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"BALANCED_REPLICATION.md"),plan=sha_file(PLAN),
              source=sha_file(source),weighted_seed42=sha_file(BASELINE/"receipt.json"),
              isolated_seed42=sha_file(ISOLATED/"receipt.json"),seeds=list(SEEDS),
              configurations={k:list(v) for k,v in CONFIGS.items()})
    if SPEC.exists():
        assert read_json(SPEC)==spec
    else:
        write(SPEC,spec)
    data=Banks()
    prior=prior_inputs(data,ISOLATED_SPEC)
    histories=history_inputs(data,sha_file(SPEC))
    train=data.panels["train"]
    held,physical,_=data.panels["held"]
    rows=held.to_dict("records")
    for q in rows:
        q["actual_dt_s"]=q.get("dt",float("nan"))
        q["source_equivalent_dt_s"]=q["actual_dt_s"]
        q["case"]=str(q["group"])
        for col in ("dt","boundary"):
            if pd.isna(q.get(col)):
                q.pop(col,None)
    target=physical["y"]
    meta=SimpleNamespace(rows=rows,target=target,mask=torch.ones_like(target[:,0],dtype=torch.bool))
    mse={a:weights(train,a) for a in ("prior_final","fixed_H")}
    all_rows=[]
    action_rows=[]
    fits={}
    new_updates=0
    core.DEFINITION=SPEC
    core.RotatingState=IsolatedState
    for seed in SEEDS:
        orders=Orders(train[0],data,"broad",seed)
        order=[orders.draw() for _ in range(core.STEPS[-1])]
        direct_receipt=ISOLATED/f"ordinary_logit/regular/{seed}/parallel/order.json"
        if seed==42:
            direct_receipt=BASELINE/"prior_final/order.json"
        assert read_json(direct_receipt)==order
        for arm,(anchor,query,weighted) in CONFIGS.items():
            if seed==42 and arm in ("prior_plain","prior_balanced"):
                continue
            bank=prior if query=="native" else histories[anchor]
            scale=mse[anchor]
            w=scale.pow(-.5)
            projected=torch.as_tensor(train[0].domain.map(w).to_numpy(),dtype=torch.float32)
            norm=projected[torch.as_tensor(order)].mean()
            sample=projected/norm if weighted else None
            folder=OUT/str(seed)/arm
            folder.mkdir(exist_ok=True,parents=True)
            chosen=w/float(norm) if weighted else pd.Series(1.,index=scale.index)
            weight_file=folder/"weights.csv"
            if not weight_file.exists():
                pd.DataFrame(dict(frozen_train_mse=scale,weight=chosen)).to_csv(weight_file)
            new_updates+=fit(bank["train"],train[1]["y"],order,sample,folder,seed)
            fits[f"{seed}/{arm}"]=sha_file(folder/"receipt.json")
            for step in core.STEPS:
                y,actions=core.score_fit("held","parallel",folder,target,bank["held"],rows,step,seed)
                all_rows.extend(dict(r,anchor=anchor) for r in core.records(meta,y,"broad",arm,step,seed))
                action_rows.extend(dict(r,arm=arm,anchor=anchor) for r in actions)
            print(seed,arm,"complete",flush=True)
    q=pd.DataFrame(all_rows)
    keys=["domain","file","rate","origin","member","arm","seed","checkpoint"]
    assert not q.duplicated([*keys,"lead"]).any() and q.groupby(keys).lead.nunique().eq(20).all()
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(action_rows).to_csv(OUT/"utility.csv.gz",index=False,compression=GZIP)
    write(OUT/"receipt.json",dict(definition=sha_file(SPEC),fits=fits,rows=len(q),registered_updates=len(fits)*core.STEPS[-1],
          executed_updates_this_invocation=new_updates,new_native_denoises=0,products={p.name:sha_file(p) for p in OUT.glob("*.csv.gz")}))


if __name__=="__main__":
    main()
