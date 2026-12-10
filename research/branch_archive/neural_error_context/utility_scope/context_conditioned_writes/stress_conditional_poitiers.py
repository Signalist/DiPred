"""Score the trained write on the already-opened masked Poitiers PIV release."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
MIXED=HERE.parent/"mixed_piv_state"
OUT=HERE/"poitiers"
ARMS=("local_additive","local_product")
SEEDS=(42,7,109)
FOLD=3

sys.path.insert(0,str(MIXED))
from stress_poitiers import OLD, old_data


def issue():
    from dataset_v5 import LOCAL
    from fit_conditional_writes import OUT as FIT, predict
    from fit_dynamic import setup
    from fit_phase import trusted
    from kinematics_data import digest
    from piv_bridge import common,frozen_io_tag
    from split_field_net import inputs

    setup()
    receipt=trusted(MIXED/"poitiers","input.json")
    spec=json.loads((MIXED/"poitiers"/"input.json").read_text())
    assert not spec["labels_loaded"] and receipt["native_and_mask_lead_parity"]
    root=LOCAL/"mixed_piv_state"
    path=root/spec["local_name"]
    assert digest(path)==spec["tensor"]
    obs=torch.load(path,map_location="cpu",weights_only=True)
    a=common(pd.DataFrame({"rate":[2]*len(obs["x"])}),obs)
    v=frozen_io_tag(a)[str(FOLD)]
    p=inputs(a["x"],a["signed"],a["rate"],v["h"],a["native"],v["h"],v["centre"])
    all_,archived={},{}
    for seed in SEEDS:
        for arm in ARMS:
            ck=FIT/str(seed)/str(FOLD)/arm/"step1440.pt"
            velocity,_,_=predict(p,arm,ck)
            if arm not in all_:
                all_[arm]={}
            all_[arm][str(seed)]=velocity.cpu()/spec["scaling"]
            archived[f"{seed}/{arm}"]=digest(ck)
    dest=root/"conditional_writes_old_poitiers.pt"
    torch.save(all_,dest)
    OUT.mkdir(exist_ok=True)
    (OUT/"issue.json").write_text(json.dumps(dict(lineage=digest(MIXED/"poitiers"/"input.json"),
                                               tensor=dest.name,sha256=digest(dest),checkpoints=archived,
                                               no_target_read=True,new_native_denoises=0,
                                               code=digest(Path(__file__))),indent=2,sort_keys=True)+"\n")


def score():
    from acquire_poitiers import sha_file,write
    from dataset_v5 import LOCAL
    from sampling_context.score_context import boot,gain
    from score_external import GZIP,measurements

    torch.set_num_threads(4)
    issue_record=json.loads((OUT/"issue.json").read_text())
    data=LOCAL/"mixed_piv_state"/issue_record["tensor"]
    assert sha_file(data)==issue_record["sha256"]
    predictions=torch.load(data,map_location="cpu",weights_only=True)
    raw,target,truth=old_data(True)
    points=[]
    for arm,all_ in predictions.items():
        for seed,v in all_.items():
            points.extend(measurements(raw["rows"],arm,int(seed),v,truth["y"],truth["mask"]))
    new=pd.DataFrame(points)
    old=pd.read_csv(MIXED/"poitiers"/"physical_leads.csv.gz",float_precision="round_trip")
    published=pd.read_csv(OLD/"physical_leads.csv.gz",float_precision="round_trip")
    archive=("expanded_motion","expanded_signed","ordinary_ridge","measured_mean")
    f=pd.concat((new,old,published[published.arm.isin(archive)][new.columns]),ignore_index=True)
    keys=["arm","file","origin","seed"]
    assert not f.duplicated([*keys,"lead"]).any() and f.groupby(keys).lead.nunique().eq(20).all()
    assert f.file.nunique()==5 and new.groupby("arm").size().eq(35*20*3).all()
    new.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    selected=[("first",f.lead.eq(1)),("early5",f.lead.le(5)),("late5",f.lead.ge(16))]
    for name,idx in selected:
        f.loc[idx,name]=f.loc[idx,"mse"]
    tables=[]
    for metric in ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4"):
        case=f.groupby(["group","file","arm","seed"])[metric].mean().groupby(level=[0,1,2]).mean().unstack()
        for arm in ARMS:
            for ref in case.columns.difference([arm]):
                tables.append(dict(arm=arm,reference=ref,metric=metric,**boot(case[[arm,ref]],gain)))
    paired=pd.DataFrame(tables)
    paired.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(target=target,source=sha_file(MIXED/"poitiers"/"receipt.json"),
                                 verified_native_mask_already=True,originals=5,windows=35,
                                 new_native_denoises=0,new_confirmation_opened=0,
                                 products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))
    print(paired.query('metric=="mse" & arm=="local_additive"').to_string(index=False),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("phase",choices=("issue","score"))
    globals()[a.parse_args().phase]()
