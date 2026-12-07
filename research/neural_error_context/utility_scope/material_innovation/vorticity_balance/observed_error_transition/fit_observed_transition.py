"""Fit legal error-transition states with matched observed-input ablations."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from coverage_data import Banks
from episode_data import Support
import fit_coverage as core
from fit_balanced_replication import OUT as WIDE
from fit_cold_geometry import OUT as COLD
from fit_isolated_first import SPEC as ISOLATED_SPEC,prior_inputs
from prepare_coverage import CACHE,ROOT as SOURCE
from ridge_data import SCALE
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

from transition_model import ARMS,Transition,encode_history

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"fit"
SPEC=ROOT/"definition.json"
COLD_TARGET="numerical_cylinder"


def histories(banks,definition):
    path=CACHE/"observed_error_transition.pt"
    proof=path.with_suffix(".json")
    if proof.exists():
        assert read_json(proof)==dict(code=definition,weights=sha_file(path))
        return torch.load(path,map_location="cpu",weights_only=False)
    helper=Support()
    result={}
    for phase,(table,raw,_) in banks.panels.items():
        history=[]
        context={a:[] for a in ARMS if a!="parallel"}
        for i in range(0,len(table),8):
            group=slice(i,i+8)
            rate=torch.tensor(table.iloc[group].rate.tolist(),device="cuda")
            h,values=encode_history(raw["x"][group].cuda(),rate,helper)
            history.append(h.cpu())
            for a,v in values.items():
                context[a].append(v.cpu())
        result[phase]=dict(h=torch.cat(history),support={a:torch.cat(v) for a,v in context.items()})
        print(phase,len(table),"verified observed context",flush=True)
    saving=path.with_suffix(".part")
    torch.save(result,saving)
    saving.replace(path)
    write(proof,dict(code=definition,weights=sha_file(path)))
    return result


def inputs(phases,history,arm,idx):
    query,_,rates=(x[idx].cuda() for x in phases["query"][core.BASE])
    support=history["support"]["signed" if arm=="parallel" else arm][idx].cuda()
    raw=history["h"][idx].cuda()
    base=phases[core.BASE][idx].cuda()
    return (query,raw,support,rates,arm=="parallel"),base


def fit(arm,stage,history,target,order,folder,seed):
    folder.mkdir(parents=True,exist_ok=True)
    stamp=folder/"receipt.json"
    if stamp.exists():
        lock=read_json(stamp)
        assert lock["binding"]==sha_file(SPEC) and read_json(folder/"order.json")==order
        assert all(sha_file(folder/a)==n for a,n in lock["products"].items())
        return 0
    torch.manual_seed(seed)
    m=Transition().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=1e-4)
    logs=[]
    for optstep,idx in enumerate(order,1):
        args,base=inputs(stage,history,arm,idx)
        d,z=m(*args)
        e=((base+d-target[idx].cuda())/SCALE).square()
        if optstep==1:
            assert not d.count_nonzero()
        opt.zero_grad(set_to_none=True)
        e.mean().backward()
        g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        back=m.pair.weight.grad.norm()
        step=m.local.weight.grad.norm()
        if optstep==2:
            assert back>0 and step>0
        opt.step()
        logs.append([float(x) for x in (optstep,e.mean(),e[:,:,:1].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),g,back,step,z.var(),
                                       d.square().mean())])
        if optstep in core.STEPS:
            torch.save(m.state_dict(),folder/f"step{optstep}.pt")
    assert np.isfinite(logs).all()
    pd.DataFrame(logs,columns=["step","mse_scaled","first","early5","late5","gradient","support_gradient","transition_gradient",
                               "state_var","increment_energy"]).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(stamp,dict(binding=sha_file(SPEC),updates=len(order),parameters=sum(p.numel() for p in m.parameters()),
                     products={f.name:sha_file(f) for f in folder.iterdir() if f.name!="receipt.json"}))
    return len(order)


def model(folder,step):
    p=folder/f"step{step}.pt"
    r=read_json(folder/"receipt.json")
    assert r["binding"]==sha_file(SPEC) and r["products"][p.name]==sha_file(p)
    network=Transition().cuda().eval().requires_grad_(False)
    network.load_state_dict(torch.load(p,map_location="cuda",weights_only=True))
    return network


@torch.inference_mode()
def score(arm,phase,h,truth,rows,folder,step):
    m=model(folder,step)
    out=[]
    actions=[]
    for i in range(0,len(rows),8):
        idx=list(range(i,min(i+8,len(rows))))
        args,base=inputs(phase,h,arm,idx)
        delta,_=m(*args)
        residual=truth[idx].cuda()-base
        assert delta.isfinite().all() and delta.double().mean(2).abs().max()<5e-7
        values=torch.stack((residual.square().mean((1,2,3,4)),(residual-delta).square().mean((1,2,3,4)),
                            (residual*delta).mean((1,2,3,4)),delta.square().mean((1,2,3,4))),1).cpu().tolist()
        out.append((base+delta).cpu())
        actions.extend(dict(rows[a],baseline=r[0],mse=r[1],dot=r[2],energy=r[3]) for a,r in zip(idx,values))
    return torch.cat(out),actions


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    seed=42
    contract=dict(code=sha_file(__file__),architecture=sha_file(ROOT/"transition_model.py"),protocol=sha_file(ROOT/"PROTOCOL.md"),
                  source=sha_file(SOURCE/"coverage_source.json"),prior=sha_file(ISOLATED_SPEC),
                  cold=sha_file(COLD/"receipt.json"),wide=sha_file(WIDE/"receipt.json"),seed=seed,arms=list(ARMS))
    if SPEC.exists():
        assert read_json(SPEC)==contract
    else:
        write(SPEC,contract)
    banks=Banks()
    issued=prior_inputs(banks,ISOLATED_SPEC)
    history=histories(banks,sha_file(ROOT/"transition_model.py"))
    train,data,_=banks.panels["train"]
    held,actual,_=banks.panels["held"]
    rows=held.to_dict("records")
    for r in rows:
        r["actual_dt_s"]=r.get("dt",float("nan"))
        r["source_equivalent_dt_s"]=r["actual_dt_s"]
        r["case"]=str(r["group"])
        for key in ("dt","boundary"):
            if pd.isna(r.get(key)):
                r.pop(key,None)
    target=actual["y"]
    location=SimpleNamespace(rows=rows,target=target,mask=torch.ones_like(target[:,0],dtype=torch.bool))
    orders={"cold":read_json(COLD/f"{seed}/{COLD_TARGET}/plain/order.json"),
            "wide":read_json(WIDE/f"{seed}/prior_history_query/order.json")}
    frozen=[]
    utilities=[]
    fits={}
    updates=0
    assert not train.loc[np.ravel(orders["cold"]),"domain"].eq(COLD_TARGET).any()
    for split,order in orders.items():
        for arm in ARMS:
            root=OUT/split/arm
            updates+=fit(arm,issued["train"],history["train"],data["y"],order,root,seed)
            fits[f"{split}/{arm}"]=sha_file(root/"receipt.json")
            for step in core.STEPS:
                y,d=score(arm,issued["held"],history["held"],target,rows,root,step)
                frozen.extend(core.records(location,y,split,arm,step,seed))
                utilities.extend(dict(x,scope=split,arm=arm,checkpoint=step,seed=seed) for x in d)
            print(split,arm,"trained and scored",flush=True)
    z=pd.DataFrame(frozen)
    keys=["domain","file","origin","rate","member","scope","arm","seed","checkpoint"]
    assert not z.duplicated([*keys,"lead"]).any() and z.groupby(keys).lead.nunique().eq(20).all()
    z=z.assign(first=z.mse.where(z.lead.eq(1)),early5=z.mse.where(z.lead.le(5)),late5=z.mse.where(z.lead.ge(16)))
    z.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utilities).to_csv(OUT/"utility.csv.gz",index=False,compression=GZIP)
    write(OUT/"receipt.json",dict(definition=sha_file(SPEC),fits=fits,rows=len(z),updates=updates,new_native_denoises=0,
          products={p.name:sha_file(p) for p in OUT.glob("*.csv.gz")}))


if __name__=="__main__":
    main()
