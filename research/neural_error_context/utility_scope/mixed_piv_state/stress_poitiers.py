"""Replay the fixed mixed heads on the previously opened 0.1 s masked PIV case bank."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "material_innovation" / "vorticity_balance" / "independent_cylinder"
OLD = ARCHIVE.parent / "measured_source_transfer" / "poitiers_replay"
OUT = HERE / "poitiers"
SEEDS = (42,7,109)
ARCH = ("parallel_native","one_native")
FOLD = 3


def old_data(future=False):
    from acquire_poitiers import CACHE,sha_file
    reg, issue, target = (ARCHIVE/n for n in ("registration.json","issue.json","target.json"))
    key=sha_file(reg)[:20]
    note=json.loads(issue.read_text())
    x=CACHE/f"{key}-issued.pt"
    assert note["issued_tensor"]==sha_file(x) and note["native_denoises"]==4*note["windows"]==140
    past=torch.load(x,map_location="cpu",weights_only=False)
    assert "y" not in past and note["labels_read"]==0 and len(past["rows"])==35
    if not future:
        return past,sha_file(issue),None
    future_note=json.loads(target.read_text())
    y=CACHE/f"{key}-labels.pt"
    assert future_note["issue"]==sha_file(issue) and future_note["labels"]==sha_file(y)
    assert all(not r["excluded_content"] for r in future_note["target_ledger"])
    return past,sha_file(target),torch.load(y,map_location="cpu",weights_only=True)


def export():
    from acquire_poitiers import sha_file,write
    from dataset_v5 import LOCAL
    from poitiers_panel import VELOCITY_RATIO
    raw,receipt,_=old_data()
    rows=raw["rows"]
    specs=pd.DataFrame(rows)
    np.testing.assert_allclose(specs.actual_dt_s, .1, rtol=0, atol=3e-7)
    np.testing.assert_allclose(specs.source_equivalent_dt_s, .036, rtol=0, atol=3e-7)
    assert specs.file.nunique()==5
    point={"x":raw["x"],**{k:raw["shared"][v]*VELOCITY_RATIO for k,v in
                         (("b","native"),("v","strong_direct"),("simple","simple_refit"))}}
    assert all(v.shape==(35,2,20,32,64) and v.isfinite().all() for v in point.values())
    OUT.mkdir(exist_ok=True)
    local=LOCAL/"mixed_piv_state"/"old_poitiers_point_input.pt"
    torch.save(point,local)
    write(OUT/"input.json",dict(source=receipt,scaling=VELOCITY_RATIO,local_name=local.name,tensor=sha_file(local),
                               labels_loaded=False,windows=len(rows),old_facility=True,new_native_denoises=0))


def predict():
    from dataset_v5 import LOCAL
    from fit_dynamic import setup
    from fit_mixed_piv import OUT as FIT,numeric_model
    from fit_split_state import predict as apply
    from kinematics_data import digest
    from piv_bridge import common,frozen_io_tag
    from split_field_net import inputs
    setup()
    receipt=json.loads((OUT/"input.json").read_text())
    root=LOCAL/"mixed_piv_state"
    points=root/receipt["local_name"]
    assert digest(points)==receipt["tensor"] and not receipt["labels_loaded"]
    raw=torch.load(points,map_location="cpu",weights_only=True)
    c=common(pd.DataFrame(dict(rate=[2]*len(raw["x"]))),raw)
    r=frozen_io_tag(c)[str(FOLD)]
    p=inputs(c["x"],c["signed"],c["rate"],r["h"],c["native"],r["h"],r["centre"])
    forecasts={"frozen_split":r["centre"]/receipt["scaling"]}
    heads={}
    for seed in SEEDS:
        for kind in ARCH:
            for arm,where in (("numeric_"+kind,numeric_model(seed,FOLD,kind)),
                              ("full_"+kind,FIT/str(seed)/str(FOLD)/"full"/kind)):
                target=where/"step1440.pt"
                forecast,_,_=apply(p,kind,target)
                key=f"{seed}/{arm}"
                forecasts[key]=forecast.cpu()/receipt["scaling"]
                heads[key]=digest(target)
    target=root/"old_poitiers_mixed_predictions.pt"
    torch.save(forecasts,target)
    (OUT/"issue.json").write_text(json.dumps(dict(observation=digest(OUT/"input.json"),code=digest(Path(__file__)),
                                     heads=heads,local_name=target.name,tensor=digest(target),
                                     new_native_denoises=0,future_loaded=False),indent=2,sort_keys=True)+"\n")


def score():
    from acquire_poitiers import sha_file,write
    from analyze_alignment import render
    from dataset_v5 import LOCAL
    from sampling_context.score_context import boot,gain
    from score_external import GZIP,measurements

    torch.set_num_threads(4)
    raw,receipt,truth=old_data(True)
    spec=json.loads((OUT/"issue.json").read_text())
    path=LOCAL/"mixed_piv_state"/spec["local_name"]
    assert sha_file(path)==spec["tensor"]
    fields=torch.load(path,map_location="cpu",weights_only=True)
    base=fields.pop("frozen_split")
    current=[]
    for label,values in fields.items():
        seed,arm=label.split("/")
        current.extend(measurements(raw["rows"],arm,int(seed),values,truth["y"],truth["mask"]))
    for label,value in (("frozen_split",base),("native",raw["shared"]["native"]),
                        ("simple_refit",raw["shared"]["simple_refit"]),("strong_direct",raw["shared"]["strong_direct"])):
        current.extend(measurements(raw["rows"],label,42,value,truth["y"],truth["mask"]))
    frame=pd.DataFrame(current)
    frame.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    older=pd.read_csv(OLD/"physical_leads.csv.gz",float_precision="round_trip")
    keys_native=["file","origin","lead"]
    candidate_native=frame[frame.arm.eq("native")]
    published_native=older[older.arm.eq("native")]
    same=candidate_native.merge(published_native,on=keys_native,validate="one_to_one",suffixes=("","_published"))
    assert len(same)==len(candidate_native)==len(published_native)==700
    for k in ("area","mse"):
        np.testing.assert_array_equal(same[k],same[k+"_published"])
    q=older[older.arm.isin(("measured_mean","expanded_motion","expanded_signed","ordinary_ridge"))]
    frame=pd.concat((frame,q[frame.columns]),ignore_index=True)
    keys=["file","group","origin","seed","arm"]
    assert not frame.duplicated([*keys,"lead"]).any() and frame.groupby(keys).lead.nunique().eq(20).all()
    values=frame.groupby(["file","group","arm","seed","lead"]).mse.mean()
    curves=values.groupby(level=["file","group","arm","lead"]).mean().groupby(level=["arm","lead"]).mean().unstack("arm")
    curves.to_csv(OUT/"curves.csv")
    fig={"native":"Native DiPred","simple_refit":"SimpleRes","measured_mean":"Measured mean",
         "expanded_motion":"Measured-trained motion","full_one_native":"Mixed state",
         "numeric_one_native":"Numeric-only state","ordinary_ridge":"Ordinary ridge","full_parallel_native":"Mixed parallel"}
    render(curves,fig,OUT/"poitiers")
    for name,where in (("first",frame.lead.eq(1)),("early5",frame.lead.le(5)),("late5",frame.lead.ge(16))):
        frame.loc[where,name]=frame.loc[where,"mse"]
    metrics=("mse","first","early5","late5","mean_field","dynamic","lag1","lag4")
    results=[]
    for seed in (None,*SEEDS):
        fixed=("native","simple_refit","strong_direct","frozen_split","measured_mean","ordinary_ridge")
        v=frame if seed is None else frame[frame.seed.eq(seed)|frame.arm.isin(fixed)]
        by=v.groupby(["group","file","arm","seed"])[list(metrics)].mean().groupby(level=[0,1,2]).mean()
        for m in metrics:
            t=by[m].unstack("arm")
            for arm in ("full_parallel_native","full_one_native"):
                for ref in t.columns.difference([arm]):
                    results.append(dict(seed="mean_seed" if seed is None else seed,metric=m,arm=arm,
                                        reference=ref,**boot(t[[arm,ref]],gain)))
    contrasts=pd.DataFrame(results)
    contrasts.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(issue=sha_file(OUT/"issue.json"),target=receipt,
               prior_published_mask_scores=sha_file(OLD/"receipt.json"),originals=int(frame.file.nunique()),
               elapsed_clock_s=.1,source_equivalent_dt_s=.036,issued_source_equivalent_rate=2,
               native_and_mask_lead_parity=True,old_facility=True,
               new_native_denoises=0,new_confirmation_opened=0,
               products={f.name:sha_file(f) for f in OUT.iterdir() if f.is_file() and f.name!="receipt.json"}))
    print(contrasts.query('seed=="mean_seed" & metric=="mse" & arm=="full_one_native"').to_string(index=False),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("export","predict","score"))
    globals()[a.parse_args().stage]()
