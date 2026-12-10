"""Reuse the registered single-trajectory issue while independently constructing history-only arms."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cylinder_data import HISTORY
from episode_data import Support
from fit_confidence import clock_apply
from fit_cylinder_state import predict,restore,verify_clock
from fit_material import set_device
from history_basis import native_defaults
from innovation_fields import InnovationReadout
from issue_cylinder_state import frozen_spatial_issue
from kinematics_data import digest
from motion_controls import SEEDS
from motion_query import RESULTS as QUERY,legal_bank
from physical_metrics import rows
from projected_phase import short_issues
from run_factorial import FROZEN_ZERO,HERE,OUT,WEIGHTS,ZERO
from run_innovations import FROZEN,KEYS,RUNS as PARENT_RUNS,STEPS,InputBank,infer,read_json,write
from score_factorial import CELLS,RESULT,controls,fixed_cells
from score_innovations import METRICS,shared_clock
from transfer_innovations import PREVIOUS,PRIOR_CACHE,get

DEST=HERE/"transfer"
LOCK=DEST/"freeze.json"
CACHE=Path(os.environ.get("DIPRED_FACTORIAL_TRANSFER_CACHE","/tmp/dipred-factorial-transfer"))
PARENT_TRANSFER=HERE.parent/"aligned_innovations/transfer"
PARENT_PREDICTION_CACHE=Path(os.environ.get("DIPRED_INNOVATION_TRANSFER_CACHE","/tmp/dipred-innovation-transfer"))


def spec():
    specs={}
    for seed in SEEDS:
        cells={}
        root={c:OUT/str(seed)/c for c in (*CELLS[1:3],"history_proxy","strict_history")}
        root.update({CELLS[0]:PARENT_RUNS/str(seed),CELLS[3]:PARENT_RUNS/f"in_fit_{seed}"})
        for c,d in root.items():
            cells[c]={}
            arms=("history",) if c in ("history_proxy","strict_history") else ("current","history")
            for arm in arms:
                r=d/arm
                p=r/f"step{STEPS[-1]}.pt"
                receipt=read_json(r/"receipt.json")
                assert digest(p)==receipt["products"][p.name]
                cells[c][arm]=dict(path=os.path.relpath(p,HERE),sha256=digest(p))
        specs[str(seed)]=cells
    return dict(seeds=list(SEEDS),heads=specs,threshold_file=digest(RESULT/"native_access.csv"),
                crossed_results=digest(RESULT/"factorial.csv"),previous_issue=digest(PREVIOUS/"issue.json"),
                previous_targets=digest(PREVIOUS/"target.json"),previous_full_exposure_issue=digest(PARENT_TRANSFER/"issued.json"),
                strict_receipt=digest(WEIGHTS),run_code=digest(Path(__file__)),protocol=digest(HERE/"TRANSFER_PROTOCOL.md"),
                archived_native_labels=[99,66,33,0],independent_confirmation_opened=0,new_native_denoises=0)


def freeze():
    DEST.mkdir(exist_ok=True)
    s=spec()
    if LOCK.exists():
        assert read_json(LOCK)==json.loads(json.dumps(s))
    else:
        write(LOCK,s)
    print("Frozen six matched cells and three seed sets before extension issuance",flush=True)
    return s


def checkpoint(specification):
    path=HERE/specification["path"]
    assert digest(path)==specification["sha256"]
    m=InnovationReadout().cuda().eval()
    m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return m


def cached_inputs():
    source=read_json(PREVIOUS/"issue.json")
    older=read_json(PARENT_TRANSFER/"issued.json")
    suffix=digest(PARENT_TRANSFER/"freeze.json")[:20]+"-issued.pt"
    assert older["old_native_issuance_sha256"]==source["issued_sha256"]
    original=get(PRIOR_CACHE/source["issued_path"],source["issued_sha256"])
    repeated=get(PARENT_PREDICTION_CACHE/suffix,older["cache_sha256"])
    assert original["rows"]==repeated["meta"] and torch.equal(original["x"],repeated["x"])
    return original,repeated["predictions"]


def issue(config):
    dst=CACHE/(digest(LOCK)[:20]+"-issued.pt")
    if dst.exists() and (DEST/"issued.json").exists():
        proof=read_json(DEST/"issued.json")
        assert proof["frozen"]==digest(LOCK) and proof["cache_sha256"]==digest(dst)
        return dst
    original,repeated=cached_inputs()
    x=original["x"].cuda()
    m=pd.DataFrame(original["rows"])
    old=original["prediction"]
    history=frozen_spatial_issue("history_endpoint")
    table=m.assign(dx=history.dx,dy=history.dy)
    native_defaults()
    support=Support()
    with torch.no_grad():
        h=torch.cat([history.engine.run(a) for a in x.split(8)])
        hindcast=torch.cat([short_issues(a.contiguous(),support) for a in x.split(8)])
    history_spatial=history.predict(x,h,table)
    assert not history.engine.steps
    zero_input={"x":x,HISTORY:history_spatial,"history_endpoint":h,"hindcast":hindcast}
    native=old["native"].cuda()
    match=float((history_spatial-old[HISTORY].cuda()).square().mean().sqrt())
    assert match<2e-4,match
    pointer=read_json(WEIGHTS)["models"]["motion_zero_native"]
    fits={}
    drifts={}
    for seed,methods in config["heads"].items():
        fit=read_json(OUT/seed/"lock.json")
        zero=restore("history_only",600,QUERY/"motion_zero_native"/seed,{"heads":{"history_only":pointer[seed]}})
        issued_zero=predict(zero,legal_bank(zero_input,table,"motion_zero_native"),table,"history_only")
        actual_rms=(issued_zero-old[f"motion_zero_native__{seed}"].cuda()).square().mean().sqrt().item()
        assert actual_rms<2e-4,actual_rms
        vzero,_=clock_apply({int(k):v for k,v in fit["strict_clock"].items()},table,history_spatial,issued_zero-history_spatial)
        v=old[f"motion_fit_clock__{seed}"].cuda()
        features=dict(x=x,native=native,history_endpoint=h,**{HISTORY:history_spatial})
        xfeatures=dict(features,native=history_spatial)
        native_bank=InputBank(features,v,table)
        proxy_bank=InputBank(xfeatures,v,table)
        strictly_history=InputBank(xfeatures,vzero,table)
        predictions={name:{} for name in methods}
        checks={}
        for cell,models in methods.items():
            bank = strictly_history if cell=="strict_history" else proxy_bank if cell=="history_proxy" else native_bank
            for arm,r in models.items():
                point=infer(checkpoint(r),bank,arm).cpu()
                assert point.isfinite().all()
                predictions[cell][arm]=point
                if cell==CELLS[3]:
                    error=(point-repeated[f"{arm}__{seed}"]).square().mean().sqrt().item()
                    assert error<4e-4,error
                    checks[arm]=error
        refs={k:old[k] for k in ("native","simple_refit","prior_final","strong_direct","linear","empirical","fforma6","spatial_midpoint")}
        refs.update({FROZEN:v.cpu(),ZERO:vzero.cpu(),FROZEN_ZERO:issued_zero.cpu(),HISTORY:history_spatial.cpu()})
        fits[seed]=dict(predictions=predictions,references=refs)
        drifts[seed]=dict(zero_raw_rms=actual_rms,previous_full_rms=checks)
        print("Issued",len(table),"observed-only windows for seed",seed,flush=True)
    dst.parent.mkdir(exist_ok=True,parents=True)
    temp=dst.with_suffix(".part")
    torch.save(dict(x=original["x"],meta=original["rows"],predictions=fits),temp)
    temp.replace(dst)
    write(DEST/"issued.json",dict(frozen=digest(LOCK),cache_sha256=digest(dst),windows=len(table),
          original_files=int(table.file.nunique()),history_spatial_rms=match,prior_matches=drifts,
          strict_native_calls=0,new_native_denoises=0,independent_confirmation_opened=0))
    return dst


def score(dst):
    pin=read_json(DEST/"issued.json")
    assert pin["frozen"]==digest(LOCK)
    issued=get(dst,pin["cache_sha256"])
    old=read_json(PREVIOUS/"target.json")
    y=get(PRIOR_CACHE/old["target_path"],old["target_sha256"])
    meta=pd.DataFrame(issued["meta"])
    verify_clock(meta,dict(x=issued["x"],y=y["y"]))
    for name in ("file","origin","boundary","member","rate"):
        assert meta[name].tolist()==[r[name] for r in y["rows"]]
    physical=[]
    records=meta[list(KEYS)].to_dict("records")
    for s,b in issued["predictions"].items():
        refs=b["references"]
        c,z=refs[FROZEN],refs[ZERO]
        for arm,p in refs.items():
            center=z if arm in (ZERO,FROZEN_ZERO,HISTORY) else c
            physical.extend(dict(r,cell="baseline",checkpoint=600,seed=int(s))
                            for r in rows(records,arm,p,y["y"],center))
        for cell,by_arm in b["predictions"].items():
            for arm,p in by_arm.items():
                center=z if cell=="strict_history" else c
                physical.extend(dict(r,cell=cell,checkpoint=600,seed=int(s))
                                for r in rows(records,arm,p,y["y"],center))
    raw=pd.DataFrame(physical)
    ids=[*KEYS,"cell","arm","seed","checkpoint"]
    assert not raw.duplicated([*ids,"lead"]).any() and raw.groupby(ids).lead.nunique().eq(20).all()
    raw.to_csv(DEST/"physical_leads.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    w=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                 late5=raw.mse.where(raw.lead.ge(16)),utility=2*raw["dot"]-raw.energy)
    cols=["panel","group","file","rate","arm","cell","seed","checkpoint"]
    full=w.groupby(cols)[list(METRICS)+["utility","energy","dot"]].mean().reset_index()
    full.to_csv(DEST/"files.csv",index=False)
    shared=shared_clock(w).groupby(cols+["physical_lead"]).mse.mean().reset_index()
    shared.to_csv(DEST/"common_clock.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    cross=[]
    arms=[]
    for mode,t in (("whole",full),("common_clock",shared)):
        for scope,a in (("full_sample",t),("both_rates",t.assign(rate=0))):
            cross.extend(dict(scope=mode,rate_aggregation=scope,**r) for r in fixed_cells(a))
            arms.extend(dict(rate_aggregation=scope,**r) for r in controls(a,mode))
    pd.DataFrame(cross).to_csv(DEST/"factorial.csv",index=False)
    pd.DataFrame(arms).to_csv(DEST/"native_access.csv",index=False)
    products=("physical_leads.csv.gz","files.csv","common_clock.csv.gz","factorial.csv","native_access.csv")
    write(DEST/"receipt.json",dict(code=digest(Path(__file__)),frozen=digest(LOCK),issued=digest(DEST/"issued.json"),
        products={k:digest(DEST/k) for k in products},records=len(raw),files=int(meta.file.nunique()),
        windows=len(meta),new_native_denoises=0,independent_confirmation_opened=0))
    print(len(raw),"matched transfer lead records",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-only",action="store_true")
    a=p.parse_args()
    set_device()
    torch.set_num_threads(4)
    config=freeze()
    if not a.freeze_only:
        score(issue(config))
