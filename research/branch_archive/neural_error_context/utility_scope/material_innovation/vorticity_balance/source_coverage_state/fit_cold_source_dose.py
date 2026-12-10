"""Restore nested target-geometry file coverage using the same removed batch slots."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from coverage_data import Banks
import fit_balanced_replication as balance
import fit_coverage as core
from fit_cold_geometry import OUT as COLD
from fit_isolated_first import IsolatedState,SPEC as ISOLATED_SPEC,prior_inputs
from prepare_coverage import ROOT
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"cold_source_dose_fit"
SPEC=ROOT/"cold_source_dose_definition.json"
TARGET="numerical_cylinder"
DOSES=(1,4)


def restored_order(table,broad,cold,names,seed):
    source=table[table.domain.eq(TARGET)]
    available={f:[g.sort_values("rate").index.to_list() for _,g in source[source.file.eq(f)].groupby("boundary")] for f in names}
    rng=np.random.default_rng(seed)
    order=[]
    j=0
    for orig,changed in zip(broad,cold):
        b=list(changed)
        for i in (4,6):
            if table.loc[orig[i],"domain"]!=TARGET:
                assert b[i:i+2]==orig[i:i+2]
                continue
            f=names[j%len(names)]
            links=available[f]
            b[i:i+2]=links[rng.integers(len(links))]
            j+=1
        order.append(b)
    frames=table.loc[np.ravel(order)]
    got=frames[frames.domain.eq(TARGET)]
    assert got.file.nunique()==len(names) and got.rate.eq(1).sum()==j and got.rate.eq(2).sum()==j
    return order,j


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    info=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"COLD_SOURCE_DOSE.md"),cold=sha_file(COLD/"receipt.json"),
              wide=sha_file(balance.OUT/"receipt.json"),seeds=list(balance.SEEDS),doses=list(DOSES))
    if SPEC.exists():
        assert read_json(SPEC)==info
    else:
        write(SPEC,info)
    data=Banks()
    bank=prior_inputs(data,ISOLATED_SPEC)
    table,raw,_=data.panels["train"]
    held,z,_=data.panels["held"]
    ids=held.index[held.domain.eq(TARGET)].to_list()
    labels=held.loc[ids].to_dict("records")
    for r in labels:
        r["actual_dt_s"]=r["dt"]
        r["source_equivalent_dt_s"]=r["dt"]
        r["case"]=str(r["group"])
    target=z["y"][ids]
    eval_=dict(query={core.BASE:tuple(q[ids] for q in bank["held"]["query"][core.BASE])},native_direct=bank["held"][core.BASE][ids])
    meta=SimpleNamespace(rows=labels,target=target,mask=torch.ones_like(target[:,0],dtype=torch.bool))
    source=table[table.domain.eq(TARGET)][["group","file"]].drop_duplicates().sort_values(["group","file"])
    files=source.file.to_list()
    pool={1:[files[len(files)//2]],4:[files[round((len(files)-1)*u)] for u in (.125,.375,.625,.875)]}
    pool[4][2]=pool[1][0]
    assert len(set(pool[4]))==4
    write(OUT/"files.json",{str(d):p for d,p in pool.items()})
    balance.SPEC=SPEC
    core.DEFINITION=SPEC
    core.RotatingState=IsolatedState
    output=[]
    actions=[]
    models={}
    updates=0
    for seed in balance.SEEDS:
        wide=read_json(balance.OUT/f"{seed}/prior_history_query/order.json")
        cold=read_json(COLD/f"{seed}/{TARGET}/plain/order.json")
        for n in DOSES:
            folder=OUT/str(seed)/str(n)
            order,count=restored_order(table,wide,cold,pool[n],seed)
            updates+=balance.fit(bank["train"],raw["y"],order,None,folder,seed)
            models[f"{seed}/{n}"]=sha_file(folder/"receipt.json")
            for step in core.STEPS:
                pred,u=core.score_fit("held","parallel",folder,target,eval_,labels,step,seed)
                name=f"dose_{n}"
                output.extend(core.records(meta,pred,"dose",name,step,seed))
                actions.extend(dict(r,arm=name,dose=n,training_target_pairs=count) for r in u)
            print(seed,n,"scored",flush=True)
    q=pd.DataFrame(output)
    keys=["arm","file","rate","origin","member","seed","checkpoint"]
    assert not q.duplicated([*keys,"lead"]).any() and q.groupby(keys).lead.nunique().eq(20).all()
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(actions).to_csv(OUT/"utility.csv.gz",index=False,compression=GZIP)
    write(OUT/"receipt.json",dict(definition=sha_file(SPEC),fits=models,registered_updates=len(models)*core.STEPS[-1],
          executed_updates_this_invocation=updates,new_native_denoises=0,
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.is_file() and p.name!="receipt.json"}))


if __name__=="__main__":
    main()
