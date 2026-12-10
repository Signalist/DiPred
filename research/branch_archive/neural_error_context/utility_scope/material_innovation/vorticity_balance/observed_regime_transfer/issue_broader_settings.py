"""Archive the same frozen forecast on additional distinct training conditions."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE, fingerprint, save, take_source
from acquire_poitiers import sha_file,write
from issue_prospective_band import CHECKPOINT,Forecaster,TIMES
from issue_released import REGISTER as EXISTING, ISSUE as PREV_ISSUE, TARGET as PREV_TARGET, verified
from issue_training_windows import previous
from native_components_history import SEEDS
from prepare_density import assert_no_repeated_frames,projected
from register_prospective_band import CAMP,COHORTS,DOMAIN,canon
from regime_data import ROOT
from run_innovations import read_json
from train_prefix import configure

OUT=ROOT/"coverage"
REGISTER=OUT/"registration.json"
SOURCE=ROOT.parent/"calibrated_transfer"/"freeze.json"
RECEIPT=OUT/"issue.json"
TARGET=OUT/"target.json"


def register():
    notes=read_json(SOURCE)
    baseline=read_json(EXISTING)
    formats=("x_sha","y_sha","raw_dx","raw_dy","h","w")
    reference=baseline["cases"][0]["coordinate_audit"]
    known={canon(p["file"]) for p in baseline["cases"]}
    reserved={}
    for p in (CAMP/"reservation.json",COHORTS/"reservation.json",COHORTS/"realpde_remaining_reservation.json"):
        q=read_json(p)
        data=[*q.get("records",[]),*(x for group in q.get("panels",{}).values() for x in group)]
        known.update(canon(v["file"]) for v in data if v.get("domain")==DOMAIN and v.get("file"))
        reserved[str(p.relative_to(CAMP))]=sha_file(p)
    records=[]
    excluded=[]
    candidates=(120,300,500,700)
    for r in notes["source_data"]:
        assert all(r["coordinate_audit"][k]==reference[k] for k in formats)
        assert r["domain"]==DOMAIN and r["modality"]=="numerical"
        if canon(r["file"]) in known:
            excluded.append(dict(file=r["file"],reason="current reservation or existing release source"))
            continue
        steps=sorted([*r["ends"],*candidates])
        assert all(b-a>=79 for a,b in zip(steps,steps[1:])) and steps[-1]+40<r["available_frames"]
        records.append(dict(r,ends=list(candidates),prior_endpoints=r["ends"],panel="broader_settings_training"))
    assert len(records)==12 and len({c["file"] for c in records})==12 and len(excluded)==1
    configuration=dict(cases=records,excluded=excluded,source=sha_file(SOURCE),prior=sha_file(EXISTING),
        pipeline=sha_file(Path(__file__)),protocol=sha_file(ROOT/"COVERAGE_PROTOCOL.md"),
        reservations=reserved,checkpoint=sha_file(CHECKPOINT),steps=TIMES,seeds=list(SEEDS),
        new_confirmation_opened=0,target_values_read=0)
    if REGISTER.is_file():
        assert read_json(REGISTER)==configuration
    else:
        write(REGISTER,configuration)
    return records


def cache(note):
    return CACHE/f"dipred-regime-coverage-{sha_file(REGISTER)[:20]}-{note}.pt"


def issued(cases):
    if RECEIPT.is_file():
        assert read_json(RECEIPT)["tensor"]==sha_file(cache("issued"))
        return
    assert not TARGET.exists()
    f=Forecaster()
    observations,refs,rows=[],[],[]
    for record in cases:
        x,meta=take_source(record,"observed")
        fields={}
        for rate in (1,2):
            ii=[i for i,r in enumerate(meta) if r["rate"]==rate]
            shared,readers=f(x[ii].cuda().contiguous(),rate)
            calls=f.spatial.engine.reference.denoises
            assert f.spatial.engine.steps==TIMES and calls==4*len(ii)
            assert all(p.pure_history.spatial.engine.steps==[] for p in f.seed.values())
            a,b=(torch.stack([readers[str(s)][label] for s in SEEDS]).mean(0)
                 for label in ("full","strict_full"))
            for j,i in enumerate(ii):
                fields[i]=dict(full_ensemble=a[j],history_ensemble=b[j],native=shared["native"][j])
                meta[i].update(native_denoises=4,x_sha256=fingerprint(x[i]),
                    **{k+"_sha256":fingerprint(v) for k,v in fields[i].items()})
        observations.append(x)
        refs.extend(fields[j] for j in range(len(meta)))
        rows.extend(meta)
        print(record["file"],len(meta),"new conditions issued",flush=True)
    assert len(rows)==len(refs)==96
    out=cache("issued")
    stack={k:torch.stack([a[k] for a in refs]) for k in refs[0]}
    save(dict(x=torch.cat(observations),refs=stack,rows=rows),out)
    ledger=OUT/"issued.csv"
    pd.DataFrame(rows).to_csv(ledger,index=False)
    write(RECEIPT,dict(registration=sha_file(REGISTER),file=out.name,tensor=sha_file(out),
        target_values_read=0,new_confirmation_opened=0,windows=len(rows),new_native_denoises=sum(r["native_denoises"] for r in rows),
        products={ledger.name:sha_file(ledger)}))


def target(cases):
    note=read_json(RECEIPT)
    path=cache("issued")
    assert note["tensor"]==sha_file(path) and note["target_values_read"]==0
    if TARGET.exists():
        done=read_json(TARGET)
        assert done["issue"]==sha_file(RECEIPT) and done["tensor"]==sha_file(cache("target"))
        return
    x=torch.load(path,map_location="cpu",weights_only=False)
    y,rows=projected(cases,"target")
    assert len(rows)==len(x["rows"]) and all(a=={k:b[k] for k in a} for a,b in zip(rows,x["rows"]))
    old,_=previous(include_targets=True)
    middle,_=verified(PREV_ISSUE,"issue")
    middle_y,_=verified(PREV_TARGET,"target")
    existing={"old_evaluation":dict(x=old["x"],y=old["y"],rows=pd.DataFrame(old["rows"])),
              "old_source":dict(x=middle["x"],y=middle_y["y"],rows=pd.DataFrame(middle["rows"]))}
    earlier=[dict(r,ends=r["prior_endpoints"]) for r in cases]
    earlier_x,earlier_rows=projected(earlier,"observed")
    earlier_y,earlier_labels=projected(earlier,"target")
    assert earlier_rows==earlier_labels
    existing["previous_settings_endpoints"]=dict(x=earlier_x,y=earlier_y,rows=pd.DataFrame(earlier_rows))
    audited=assert_no_repeated_frames(x,y,existing)
    dest=cache("target")
    assert not TARGET.exists()
    save(dict(y=y,rows=rows),dest)
    write(TARGET,dict(registration=sha_file(REGISTER),issue=sha_file(RECEIPT),overlap=audited,
        file=dest.name,tensor=sha_file(dest),new_confirmation_opened=0))
    print(audited,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("register","issue","target"))
    opt=p.parse_args()
    configure()
    OUT.mkdir(parents=True,exist_ok=True)
    cases=register()
    if opt.stage=="issue":
        issued(cases)
    elif opt.stage=="target":
        target(cases)
