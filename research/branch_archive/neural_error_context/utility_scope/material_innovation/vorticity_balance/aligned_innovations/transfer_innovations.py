"""Freeze and test a historical-message increment on the registered forcing extension."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cylinder_data import HISTORY
from fit_cylinder_state import verify_clock
from fit_material import set_device
from innovation_fields import ARMS, InnovationReadout
from issue_cylinder_state import frozen_spatial_issue
from kinematics_data import digest
from motion_controls import SEEDS
from physical_metrics import rows
from run_innovations import FROZEN, HERE, InputBank, KEYS, RUNS, STEPS, infer, read_json, write
from score_innovations import score

PREVIOUS = HERE.parent/"calibrated_transfer"
PRIOR_CACHE = Path(os.environ.get("DIPRED_CALIBRATED_TRANSFER_CACHE","/tmp/dipred-calibrated-transfer-v1"))
CACHE = Path(os.environ.get("DIPRED_INNOVATION_TRANSFER_CACHE","/tmp/dipred-innovation-transfer"))
DEST = HERE/"transfer"
LOCK = DEST/"freeze.json"
CANDIDATE = "history"


def frozen_spec():
    refs = {}
    for seed in SEEDS:
        root=RUNS/f"in_fit_{seed}"
        final=read_json(root/"receipt.json")
        marker=read_json(root/"exposure_receipt.json")
        assert marker["in_fit"]==digest(root/"receipt.json")
        refs[str(seed)]={}
        for arm in ARMS:
            details=root/arm/"receipt.json"
            assert digest(details)==final["arms"][arm]
            key=f"step{STEPS[-1]}.pt"
            sha=read_json(details)["products"][key]
            file=root/arm/key
            assert digest(file)==sha
            refs[str(seed)][arm]=dict(path=str(file.relative_to(HERE)),sha256=sha)
    source=read_json(PREVIOUS/"issue.json")
    targets=read_json(PREVIOUS/"target.json")
    assert source["issued_sha256"]==targets["issued_sha256"]
    validation=HERE/"full_fit_results/paired.csv"
    data=pd.read_csv(validation)
    subset=data.loc[data.seed.eq(0)&data.checkpoint.eq(600)&data.scope.eq("whole")&
                    data.arm.eq(CANDIDATE)&data.reference.eq(FROZEN)&data.metric.isin(("mse","first"))]
    t=subset.pivot(index=["panel","rate"],columns="metric",values="effect_pct")
    assert len(t)==4 and t.mse.ge(1).all() and t["first"].ge(-1).all()
    return dict(candidate=CANDIDATE,control_arms=sorted(set(ARMS)-{CANDIDATE}),checkpoint=STEPS[-1],
         seeds=list(SEEDS),weights=refs,qualification=t.reset_index().to_dict("records"),
         qualifications_paired_table=digest(validation),protocol=digest(HERE/"TRANSFER_PROTOCOL.md"),
         code=digest(Path(__file__)),model=digest(HERE/"innovation_fields.py"),
         prior_locked_forecasts=digest(PREVIOUS/"issue.json"),prior_target_receipt=digest(PREVIOUS/"target.json"),
         independent_confirmation_opened=0,new_native_denoises=0)


def freeze():
    record=frozen_spec()
    DEST.mkdir(exist_ok=True)
    if LOCK.exists():
        assert read_json(LOCK)==json.loads(json.dumps(record))
    else:
        write(LOCK,record)
    print("Frozen",len(record["weights"]),"seed sets before the transfer predictions",flush=True)
    return record


def get(path,sha):
    assert digest(path)==sha
    return torch.load(path,map_location="cpu",weights_only=False)


def issue(record):
    cached=CACHE/(digest(LOCK)[:20]+"-issued.pt")
    source=read_json(PREVIOUS/"issue.json")
    if cached.exists() and (DEST/"issued.json").exists():
        assert digest(cached)==read_json(DEST/"issued.json")["cache_sha256"]
        return cached
    loaded=get(PRIOR_CACHE/source["issued_path"],source["issued_sha256"])
    original=loaded["prediction"]
    x=loaded["x"].cuda()
    index=pd.DataFrame(loaded["rows"])
    obs=frozen_spatial_issue("history_endpoint")
    from history_basis import native_defaults
    native_defaults()
    with torch.no_grad():
        h=torch.cat([obs.engine.run(a) for a in x.split(8)])
    assert obs.engine.steps==[]
    prediction={}
    references=("native","simple_refit","prior_final","strong_state_history","empirical","fforma6","ordinary_logit",
                "strong_direct","linear","spatial_midpoint","spatial_history")
    for name in references:
        prediction[name]=original[name]
    for seed,arms in record["weights"].items():
        center=original[f"motion_fit_clock__{seed}"].cuda()
        bank=dict(x=x, native=original["native"].cuda(), history_endpoint=h, **{HISTORY:original[HISTORY].cuda()})
        context=InputBank(bank,center,index)
        prediction[f"{FROZEN}__{seed}"]=center.cpu()
        for arm,spec in arms.items():
            model=InnovationReadout().cuda().eval()
            model.load_state_dict(torch.load(HERE/spec["path"],map_location="cpu",weights_only=True))
            p=infer(model,context,arm)
            assert p.isfinite().all()
            prediction[f"{arm}__{seed}"]=p.cpu()
        print("Seed",seed,"issued",len(x),"window sets",flush=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    tmp=cached.with_suffix(".part")
    torch.save(dict(x=loaded["x"],predictions=prediction,meta=loaded["rows"]),tmp)
    tmp.replace(cached)
    write(DEST/"issued.json",dict(freeze=digest(LOCK),cache_sha256=digest(cached),
           old_native_issuance_sha256=source["issued_sha256"],windows=len(index),files=int(index.file.nunique()),
           historical_endpoint_ran_without_native=True,new_native_denoises=0,independent_confirmation_opened=0))
    return cached


def evaluate(cached):
    stamp=read_json(DEST/"issued.json")
    assert stamp["freeze"]==digest(LOCK)
    fields=get(cached,stamp["cache_sha256"])
    final=read_json(PREVIOUS/"target.json")
    assert final["issued_sha256"]==stamp["old_native_issuance_sha256"]
    target=get(PRIOR_CACHE/final["target_path"],final["target_sha256"])
    meta=pd.DataFrame(fields["meta"])
    verify_clock(meta,dict(x=fields["x"],y=target["y"]))
    for k in ("file","rate","boundary","member","origin"):
        assert meta[k].tolist()==[i[k] for i in target["rows"]]
    raw=[]
    for key,p in fields["predictions"].items():
        arm,_,s=key.partition("__")
        seeds=(int(s),) if s else SEEDS
        for seed in seeds:
            center=fields["predictions"][f"{FROZEN}__{seed}"]
            raw.extend(dict(r,checkpoint=600,seed=seed) for r in rows(
                meta[list(KEYS)].to_dict("records"),arm,p,target["y"],center))
    raw=pd.DataFrame(raw)
    f=DEST/"physical_leads.csv.gz"
    raw.to_csv(f,index=False,compression={"method":"gzip","mtime":0})
    score(raw,DEST/"results",dict(frozen=digest(LOCK),issued=digest(DEST/"issued.json"),raw=digest(f),
                                 targets=digest(PREVIOUS/"target.json")))
    print(len(raw),"raw lines from frozen transfer",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-only",action="store_true")
    a=p.parse_args()
    set_device()
    torch.set_num_threads(4)
    record=freeze()
    if not a.freeze_only:
        evaluate(issue(record))
