"""Repeat the narrow/broad recurrent-parallel comparison on the frozen logit combination."""
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from clean_direct import issue
from coverage_data import Banks,Orders,PLAN,SEED
from episode_data import Support
import fit_coverage as core
from fit_rotating import model_input
from prepare_coverage import CACHE,ROOT
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"strong_fit"
SPEC=ROOT/"strong_fit_definition.json"
ARMS=("k4","parallel")
ANCHOR="ordinary_logit"


@torch.no_grad()
def inputs(banks,proof):
    cache=CACHE/"strong_logit_features.pt"
    stamp=CACHE/"strong_logit_features.json"
    if stamp.exists():
        t=read_json(stamp)
        assert t["spec"]==proof and t["sha"]==sha_file(cache)
        return torch.load(cache,map_location="cpu",weights_only=False)
    data={}
    helper=Support()
    for label,pack in banks.panels.items():
        rows,values,refs=pack
        base=refs[ANCHOR]
        proxy=issue(pack,core.PURE)
        q=[]
        for i in range(0,len(rows),8):
            z=slice(i,i+8)
            r=torch.tensor(rows.iloc[z].rate.tolist(),device="cuda")
            a=model_input(values["x"][z].cuda(),base[z].cuda(),proxy[z].cuda(),refs["native"][z].cuda(),r,helper)
            q.append(tuple(v.cpu() for v in a))
        data[label]=dict(query={core.BASE:tuple(torch.cat(q0) for q0 in zip(*q))},native_direct=base)
    f=cache.with_suffix(".part")
    torch.save(data,f)
    f.replace(cache)
    write(stamp,dict(spec=proof,sha=sha_file(cache),targets_entering_inputs=0))
    return data


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"STRONG_ANCHOR.md"),source=sha_file(ROOT/"coverage_source.json"),
              original_fit=sha_file(core.DEFINITION),group_plan=sha_file(PLAN),anchor=ANCHOR,arms=list(ARMS),seed=SEED)
    if SPEC.exists():
        assert read_json(SPEC)==spec
    else:
        write(SPEC,spec)
    b=Banks()
    cov=inputs(b,spec)
    core.DEFINITION=SPEC
    training,targets,_=b.panels["train"]
    table,ys,refs=b.panels["held"]
    labels=table.to_dict("records")
    for r in labels:
        if pd.isna(r.get("dt")):
            r.pop("dt",None)
        if pd.isna(r.get("boundary")):
            r.pop("boundary",None)
        r["actual_dt_s"]=r.get("dt",float("nan"))
        r["source_equivalent_dt_s"]=r["actual_dt_s"]
        r["case"]=str(r["group"])
    ground=ys["y"]
    meta=SimpleNamespace(rows=labels,target=ground,mask=torch.ones_like(ground[:,0],dtype=torch.bool))
    rows=[]
    stats=[]
    models={}
    for scope in core.SCOPES:
        sampler=Orders(training,b,scope,SEED)
        order=[sampler.draw() for _ in range(core.STEPS[-1])]
        assert read_json(core.OUT/scope/"k4"/"order.json")==order
        for arm in ARMS:
            path=OUT/scope/arm
            core.train(arm,cov["train"],targets["y"],order,path,SEED)
            models[f"{scope}/{arm}"]=sha_file(path/"receipt.json")
            for step in core.STEPS:
                pre,diag=core.score_fit("held",arm,path,ground,cov["held"],labels,step,SEED)
                stats.extend(diag)
                rows.extend(core.records(meta,pre,scope,arm,step,SEED))
            print(scope,arm,"logit-anchor results",flush=True)
    for step in core.STEPS:
        for name,data in refs.items():
            rows.extend(core.records(meta,data,"reference",name,step,0))
    q=pd.DataFrame(rows)
    keys=["domain","file","rate","origin","member","scope","arm","checkpoint"]
    assert not q.duplicated([*keys,"lead"]).any() and q.groupby(keys).lead.nunique().eq(20).all()
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(stats).to_csv(OUT/"utility.csv.gz",index=False,compression=GZIP)
    write(OUT/"receipt.json",dict(definition=sha_file(SPEC),fits=models,rows=len(q),updates=len(models)*core.STEPS[-1],
          new_native_denoises=0,products={p.name:sha_file(p) for p in OUT.glob("*.csv.gz")}))


if __name__=="__main__":
    main()
