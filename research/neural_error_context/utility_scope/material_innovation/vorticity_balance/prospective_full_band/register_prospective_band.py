"""Register source files and audit already-used and new observed content."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import ARCH, take_source
from build_issue import HERE as RELATIVE, load
from kinematics_data import digest
from observed_balance import grid
from run_innovations import read_json, write
from train_prefix import configure
from train_spatial_band_motion import HERE as BAND, OUT as BAND_RUN
from strict_motion_band import OUT as STRICT_RUN
from transfer_relative import CACHE as RELATIVE_CACHE, DEST as RELATIVE_EXTENSION, LOCK as RELATIVE_LOCK
from transfer_relative import PREVIOUS, PRIOR_CACHE, get
from utility_scope.cohorts.reserve_panel import canon, metarows, readreg

HERE=Path(__file__).resolve().parent
CAMP=HERE.parents[3]
COHORTS=CAMP/"utility_scope"/"cohorts"
REGISTRY=COHORTS/"realpde_remaining_files.csv"
OTHER_RESERVE=COHORTS/"reservation.json"
VORTICITY=HERE.parent
OLD_GEOMETRY=VORTICITY/"forecast"/"windows.csv"
USED_EXTENSION=VORTICITY/"calibrated_transfer"/"freeze.json"
DOMAIN="numerical_controlled_cylinder"
NAMES=("fit","source_held","registered_replay")
LOCK=HERE/"freeze.json"
CONTENT_THRESHOLD=5


def verify_models():
    path=BAND/"prospective_candidate.json"
    controls=read_json(path)
    assert controls["lead_count"]==controls["observation_count"]==20
    assert controls["seeds"]==[42,7,109] and controls["checkpoint"]==600
    assert controls["primary"]=="full"
    for key,base in (("models",BAND_RUN),("strict_history",STRICT_RUN)):
        assert all(digest(base/s/"freeze.json")==v for s,v in controls[key].items())
    assert controls["high_band_source_fitted_parameters"]==digest(BAND/"forcing_extension/issued.json")
    assert controls["earlier_low_band_mixture"]==digest(VORTICITY/"joint_lead_readout/opportunity/receipt.json")
    return dict(path=digest(path),registry=digest(REGISTRY),reserved=digest(OTHER_RESERVE),
                old_geometry=digest(OLD_GEOMETRY),earlier_extension=digest(USED_EXTENSION))


def register():
    pins=verify_models()
    if LOCK.exists():
        record=read_json(LOCK)
        assert record["identities"]==pins and record["code"]==digest(Path(__file__))
        assert record["protocol"]==digest(HERE/"PROTOCOL.md")
        return record
    original=pd.read_csv(OLD_GEOMETRY)
    assert original.domain.eq(DOMAIN).all()
    source=original.iloc[0]
    past=read_json(USED_EXTENSION)["source_data"]
    earlier=set(original.file.map(canon))|{canon(row["file"]) for row in past}
    reserved={canon(k["file"]) for k in read_json(OTHER_RESERVE)["records"] if k["domain"]==DOMAIN}
    known,ledgers,_=readreg()
    current=pd.read_csv(REGISTRY).fillna("")
    current=current[current.domain.eq(DOMAIN)].sort_values(["group","file"])
    catalog=metarows("controlled_cylinder","numerical")
    selected,excluded=[],[]
    for q in current.itertuples(index=False):
        key=canon(q.file)
        rules=known.get(("numerical","controlled_cylinder",key),set())
        if key in earlier or rules or q.old_corrector or q.other_evaluation:
            excluded.append(dict(file=q.file,reason="used_corrector_or_other_evaluation",registry_roles=sorted(rules)))
            continue
        if key in reserved:
            excluded.append(dict(file=q.file,reason="earlier_metadata_reservation_retained"))
            continue
        if q.status!="adjacent_fit_pool" or not q.other_training:
            excluded.append(dict(file=q.file,reason="source_usage_class_not_registered"))
            continue
        val=catalog[key]
        coords=grid(val)
        if (not val["regular"] or val["dims"][1:]!=[128,256] or
            not np.isclose(val["dt"],.02,atol=2e-5) or coords["x_sha"]!=source.x_coordinate_sha or
            coords["y_sha"]!=source.y_coordinate_sha):
            excluded.append(dict(file=q.file,reason="geometry_or_clock_not_matching"))
            continue
        n=val["available_frames"]
        ends=[38,2*((n-41)//2)]
        assert ends[1]-ends[0]>=80 and val["file"]==q.file
        selected.append(dict(val,previous_adjacent_training=q.other_training,panel="prospective_same_facility",
                             ends=ends,coordinate_audit=coords))
    assert selected and len({k["file"] for k in selected})==len(selected)
    proof=dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),identities=pins,source_data=selected,
               source_files=len(selected),reynolds_groups=sorted({a["group"] for a in selected}),
               excluded=excluded,old_ledgers=ledgers,dx=float(source.dx),dy=float(source.dy),expected_clock=[.02,.04],
               native_denoising_steps=[99,66,33,0],velocity_read_during_registration=False,
               pretraining_membership="unknown",adjacent_project_training_documented=True,
               independent_confirmation_opened=0,archive_root_exists=ARCH.exists())
    write(LOCK,proof)
    print(len(selected),"same-facility original files, groups",proof["reynolds_groups"],
          "and",len(excluded),"excluded",flush=True)
    return proof


def fingerprints(x):
    return {hashlib.sha256(frame.detach().cpu().contiguous().numpy().tobytes()).digest()
            for frame in x.transpose(0,1)}


def update_history(history,series,rows):
    for x,r in zip(series,rows):
        key=canon(r["file"])
        for a in fingerprints(x):
            history[a].add(key)


def references():
    bank=defaultdict(set)
    for p in NAMES:
        values,index,y=load(p)
        rows=index.to_dict("records")
        update_history(bank,values["x"],rows)
        update_history(bank,y,rows)
    old=read_json(RELATIVE_EXTENSION/"issued.json")
    assert old["freeze"]==digest(RELATIVE_LOCK)
    a=get(RELATIVE_CACHE/(old["freeze"][:20]+"-issued.pt"),old["sha256"])
    target=read_json(PREVIOUS/"target.json")
    b=get(PRIOR_CACHE/target["target_path"],target["target_sha256"])
    update_history(bank,a["x"],a["meta"])
    update_history(bank,b["y"],b["rows"])
    return bank


def collisions(sample,history):
    counts=defaultdict(int)
    for frame in sample:
        for key in history.get(frame,()):
            counts[key]+=1
    return {k:int(v) for k,v in sorted(counts.items()) if v>=CONTENT_THRESHOLD}


def observed(record):
    path=HERE/"observed_content.json"
    if path.exists():
        stamp=read_json(path)
        assert stamp["freeze"]==digest(LOCK)
        return stamp
    history=references()
    previous_sample=defaultdict(set)
    details={}
    for row in record["source_data"]:
        x,meta=take_source(row,"observed")
        hashes=set().union(*(fingerprints(a) for a in x))
        against_old=collisions(hashes,history)
        against_new=collisions(hashes,previous_sample)
        item=dict(against_old=against_old,against_earlier_new=against_new,
                  observed_rows=len(meta),distinct_projected_frames=len(hashes),
                  windows=[hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() for v in x])
        details[row["file"]]=item
        for h in hashes:
            previous_sample[h].add(canon(row["file"]))
    stamp=dict(freeze=digest(LOCK),threshold=CONTENT_THRESHOLD,prior_projected_frame_count=len(history),
               observations=details,velocity_target_read=False,independent_confirmation_opened=0)
    write(path,stamp)
    print(len(details),"observed files,",sum(bool(x["against_old"] or x["against_earlier_new"])
          for x in details.values()),"with collisions",flush=True)
    return stamp


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-observed",action="store_true")
    args=p.parse_args()
    configure()
    r=register()
    if args.audit_observed:
        observed(r)
