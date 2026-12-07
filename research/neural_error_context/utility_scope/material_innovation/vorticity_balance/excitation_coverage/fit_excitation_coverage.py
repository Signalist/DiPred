"""Train volume-matched residual heads on narrow and broad excitation sets."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from excitation_data import LOAD_FIELDS,POOLS,ROOT,additional,catalog,indices,join,partition
from episode_data import Support
from fit_numerical import terms
from fit_operator import fit_inputs, predict, restore as restore_field,train_model
from fit_regime_probe import STEPS,evaluate,restore as restore_probe,train as train_probe
from fit_signed_state import inputs,readouts,schedule
from regime_data import cue_pack,datasets,panel
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"fit"
ARMS=("projection_power","projection_signed","field_blank","field_signed")


def extended(a,b,fields,values):
    out=join(a,b,fields)
    for k in values:
        out[k]=tuple(torch.cat((x,y)) for x,y in zip(a[k],b[k]))
    return out


def pick(data,ii,rows,fields,groups):
    a={k:data[k][ii] for k in fields}
    for key in groups:
        a[key]=tuple(t[ii] for t in data[key])
    a["rows"]=rows
    return a


def encode_full(p,helper):
    return fit_inputs(dict(x=p["x"],y=p["y"],refs=p["refs"],rows=p["rows"].to_dict("records")),helper)


def add_group(target,rows,scope):
    target.extend(dict(r,scope=scope) for r in rows)


def classify(scores,fields,step,fold,arm,seed,meta,data,ids,scope,audit):
    c=data["c"][ids].cpu()
    add_group(scores,readouts(meta,fields,arm,step,seed,"numerical",fold),scope)
    add_group(audit,terms(meta,c,fields,arm,step,seed,fold),scope)


def prep():
    old,original,identity=datasets()
    archive,added=additional()
    helper=Support()
    additional_panel=panel(archive,helper)
    packs=(old,original,additional_panel)
    full=tuple(encode_full(p,helper) for p in packs)
    return packs,full,dict(original=identity,additional=added)


def run(seed,arms):
    packs,full,identity=prep()
    old,original,novel=packs
    old_field,original_field,novel_field=full
    observed=extended(original,novel,LOAD_FIELDS,("basis","extras"))
    raw=extended(original_field,novel_field,("c","y"),("features",))
    inventory=catalog()
    assert set(observed["rows"].file)==set(inventory)
    out=OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    stamp=out/"definition.json"
    notes=dict(code=sha_file(__file__),data=sha_file(ROOT/"excitation_data.py"),protocol=sha_file(ROOT/"PROTOCOL.md"),
               identity=identity,arms=list(arms),seed=seed,steps=list(STEPS),folds=[list(x) for x in FOLDS])
    if stamp.exists():
        assert read_json(stamp)==notes
    else:
        write(stamp,notes)
    runs,records,energy,tiles,roster,coverage={},[],[],[],[],[]
    for fold,groups in enumerate(FOLDS):
        _,held=fold_arrays(old["rows"].to_dict("records"),groups)
        _,shifted=fold_arrays(novel["rows"].to_dict("records"),groups)
        slots=partition(inventory,groups)
        tests=[("original_endpoints",old,old_field,held),("broader_middle",novel,novel_field,shifted)]
        for scope,p,_,j in tests:
            meta=inputs(p,j)
            for name,pred in p["refs"].items():
                add_group(records,readouts(meta,pred[j],name,0,seed,"numerical",fold),scope)
        for k,(a,b) in slots.items():
            g,fa,_=inventory[a]
            _,fb,_=inventory[b]
            roster.append(dict(fold=fold,slot=k,group=g,narrow_file=a,broad_file=b,narrow_frequency=fa,broad_frequency=fb))
        lock=None
        for idx,pool in enumerate(POOLS):
            ii,table=indices(observed["rows"],slots,idx)
            assert not set(table.actual_file)&(set(old["rows"].iloc[held].file)|set(novel["rows"].iloc[shifted].file))
            assert not set(table.group)&set(groups)
            source=pick(observed,ii,table,LOAD_FIELDS,("basis","extras"))
            field=pick(raw,ii,table,("y","c"),("features",))
            order=schedule(source,list(range(len(ii))),seed+fold)
            if lock is None:
                lock=order
            assert order==lock
            coverage.append(dict(fold=fold,pool=pool,train_windows=len(ii),train_originals=len(slots),
                                 original_test_windows=len(held),broader_test_windows=len(shifted)))
            for arm in arms:
                name=pool+"_"+arm
                folder=out/str(fold)/name
                if arm.startswith("projection"):
                    style=arm.split("_")[1]
                    fit=cue_pack(source["fixed"],source["extras"],style)
                    train_probe(fit,source["truth"],source["active"],folder,order,seed,sha_file(stamp))
                    for scope,p,_,j in tests:
                        h=cue_pack(p["fixed"][j],tuple(e[j] for e in p["extras"]),style)
                        meta=inputs(p,j)
                        for step in STEPS:
                            with torch.inference_mode():
                                coeff=restore_probe(folder,h.shape[1],step)(h)*p["active"][j]
                            y,v,z=evaluate(meta,p,j,coeff,name,step,seed,fold)
                            add_group(records,y,scope)
                            add_group(energy,v,scope)
                            tiles.append(z.assign(scope=scope))
                else:
                    style="solve_aligned" if arm=="field_signed" else "solve_blank"
                    train_model(field,style,seed,order,folder,sha_file(stamp),False)
                    for step in STEPS:
                        net=restore_field(folder,step,False)
                        for scope,p,q,j in tests:
                            y=predict(net,q,j,style)
                            classify(records,y,step,fold,name,seed,inputs(p,j),p,j,scope,energy)
                path=str(folder.relative_to(out))
                runs[path]=sha_file(folder/"receipt.json")
                print(seed,fold,pool,arm,"complete",flush=True)
    frame=pd.DataFrame(records)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert not frame.duplicated(k+["lead"]).any() and frame.groupby(k).lead.nunique().eq(20).all()
    frame.assign(first=frame.mse.where(frame.lead.eq(1)),early5=frame.mse.where(frame.lead.le(5)),late5=frame.mse.where(frame.lead.ge(16))
        ).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(energy).to_csv(out/"signed_leads.csv.gz",index=False,compression=GZIP)
    if tiles:
        pd.concat(tiles,ignore_index=True).to_csv(out/"signed_tiles.csv.gz",index=False,compression=GZIP)
    for name,data in (("roster.csv",roster),("coverage.csv",coverage)):
        pd.DataFrame(data).to_csv(out/name,index=False)
    write(out/"receipt.json",dict(definition=sha_file(stamp),fits=runs,updates=len(runs)*STEPS[-1],
        new_native_denoises=0,new_confirmation_opened=0,
        products={p.name:sha_file(p) for p in out.iterdir() if p.is_file() and p.name!="receipt.json"}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    args=p.parse_args()
    run(args.seed,args.arms)
