"""Use identical file slots and budget to separate training time and forcing coverage."""
import argparse

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file,write
from episode_data import Support
from excitation_data import POOLS,ROOT,catalog,partition
from fit_excitation_coverage import OUT as COVERAGE,STEPS,extended,pick,prep
from fit_numerical import terms
from fit_operator import fit_inputs,predict,restore,train_model
from fit_signed_state import inputs,readouts,schedule
from replay_coverage_endpoints import OUT as REPLAY
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"time_factor"
TIMES=(38,300,500,956)
FAMILIES=("signed","blank")


def load_endpoints():
    a,b=(REPLAY/n for n in ("issue.json","target.json"))
    issued,targets=(read_json(p) for p in (a,b))
    assert targets["issue"]==sha_file(a)
    p,q=(CACHE/v["file"] for v in (issued,targets))
    assert sha_file(p)==issued["tensor"] and sha_file(q)==targets["tensor"]
    cached,truth=(torch.load(f,map_location="cpu",weights_only=False) for f in (p,q))
    keys=("file","boundary","rate","group")
    assert len(cached["rows"])==len(truth["rows"])==48
    assert all(tuple(x[k] for k in keys)==tuple(z[k] for k in keys) for x,z in zip(cached["rows"],truth["rows"]))
    assert "y" not in cached and issued["replay_denoises"]==0
    h=fit_inputs(dict(cached,y=truth["y"]),Support())
    h["refs"]=cached["refs"]
    return h,dict(issue=sha_file(a),target=sha_file(b))


def positions(rows,slots,side):
    selected=[]
    for slot,files in slots.items():
        chosen=rows[rows.file.eq(files[side])&rows.boundary.isin(TIMES)].sort_values(["boundary","rate"])
        assert chosen.boundary.tolist()==[b for b in TIMES for _ in (1,2)]
        assert chosen.rate.tolist()==[1,2]*4
        selected.extend(chosen.index.to_list())
    r=rows.iloc[selected].reset_index(drop=True).copy()
    r["actual_file"]=r["file"]
    r["file"]=[f"slot_{i:02d}" for i in slots for _ in range(8)]
    return selected,r


def apply_model(scope,seed,label,step,style,block,reference_net,indices,fold,records,diagnostics):
    meta=inputs(block,indices)
    y=predict(reference_net,block,indices,style)
    records.extend(dict(r,scope=scope) for r in readouts(meta,y,label,step,seed,"numerical",fold))
    diagnostics.extend(dict(r,scope=scope) for r in terms(meta,block["c"][indices].cpu(),y,label,step,seed,fold))


def run(seed):
    _,(original_endpoints,original_middle,broader_middle),identity=prep()
    broad_endpoints,endpoint_identity=load_endpoints()
    narrow=extended(original_endpoints,original_middle,("c","y"),("features",))
    broad=extended(broad_endpoints,broader_middle,("c","y"),("features",))
    both=extended(narrow,broad,("c","y"),("features",))
    data=(("original_endpoints",original_endpoints),("original_middle",original_middle),
          ("broader_endpoints",broad_endpoints),("broader_middle",broader_middle))
    known=catalog()
    before=COVERAGE/str(seed)
    pinned=read_json(before/"receipt.json")
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    definition=dest/"definition.json"
    config=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"TIME_FACTOR_PROTOCOL.md"),identity=identity,endpoint=endpoint_identity,
                old_fit=sha_file(before/"receipt.json"),arms=list(FAMILIES),seed=seed,steps=list(STEPS),times=list(TIMES))
    if definition.exists():
        assert read_json(definition)==config
    else:
        write(definition,config)
    scored,terms_log,models,roster=[],[],{},[]
    for fold,g in enumerate(FOLDS):
        matched=partition(known,g)
        cases=[]
        for scope,p in data:
            _,j=fold_arrays(p["rows"].to_dict("records"),g)
            cases.append((scope,p,j))
            meta=inputs(p,j)
            for name,x in p["refs"].items():
                scored.extend(dict(r,scope=scope) for r in readouts(meta,x[j],name,0,seed,"numerical",fold))
        for side,pool in enumerate(POOLS):
            i,tab=positions(both["rows"],matched,side)
            assert not set(tab.group)&set(g)
            fit=pick(both,i,tab,("c","y"),("features",))
            order=schedule(fit,list(range(len(tab))),seed+fold)
            roster.extend(dict(fold=fold,pool=pool,file=r.actual_file,group=r.group,rate=r.rate,boundary=r.boundary,
                slot=r.file) for r in tab.itertuples(index=False))
            for arm in FAMILIES:
                style="solve_blank" if arm=="blank" else "solve_aligned"
                name=f"{pool}_field_{arm}"
                old=before/str(fold)/name
                assert sha_file(old/"receipt.json")==pinned["fits"][f"{fold}/{name}"]
                assert read_json(old/"order.json")==order
                new=dest/str(fold)/name
                train_model(fit,style,seed,order,new,sha_file(definition),False)
                models[f"{fold}/{name}"]=sha_file(new/"receipt.json")
                for slot,folder in (("middle",old),("mixed",new)):
                    for step in STEPS:
                        net=restore(folder,step,False)
                        for scope,p,index in cases:
                            apply_model(scope,seed,f"{slot}_{name}",step,style,p,net,index,fold,scored,terms_log)
                print(seed,fold,pool,arm,"equal-count time replacement scored",flush=True)
    table=pd.DataFrame(scored)
    k=["file","scope","boundary","rate","arm","checkpoint"]
    assert not table.duplicated(k+["lead"]).any() and table.groupby(k).lead.nunique().eq(20).all()
    table.assign(first=table.mse.where(table.lead.eq(1)),early5=table.mse.where(table.lead.le(5)),
        late5=table.mse.where(table.lead.ge(16))).to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms_log).to_csv(dest/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(roster).to_csv(dest/"roster.csv",index=False)
    write(dest/"receipt.json",dict(definition=sha_file(definition),fits=models,updates=len(models)*STEPS[-1],
        new_native_denoises=0,new_confirmation_opened=0,
        products={p.name:sha_file(p) for p in dest.iterdir() if p.is_file() and p.name!="receipt.json"}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    run(p.parse_args().seed)
