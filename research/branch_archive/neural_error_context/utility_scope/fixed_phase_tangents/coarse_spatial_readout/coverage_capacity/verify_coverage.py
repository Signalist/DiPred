"""Recompute content isolation and validate checkpoints, matched slots, and scored frame counts."""

import json

from PIL import Image
import numpy as np
import pandas as pd
import torch

from fit_phase import trusted
from innovation_packets import numeric_inputs, numeric_targets
from stage_refinement_fields import filestamp

from coverage_data import archive, frame_hash
from spatial_model import SpatialCorrector
from train_coverage import HERE, METHODS, OUT, STEPS


def checked(path):
    r=json.loads(path.read_text())
    assert r["new_native_denoises"]==r["new_confirmation_opened"]==0
    for name,digest in r["products"].items():
        assert filestamp(path.parent/name)==digest
    return r


def verify_data():
    old,cache,_=archive("fit")
    raw,cur,_=numeric_inputs()
    target,_=numeric_targets()
    h_old=frame_hash(cache["x"],cache["y"])
    h_curr=frame_hash(raw["x"],target["y"])
    cohorts=[]
    outcomes=[]
    columns=["file","group","boundary","origin","rate"]
    for p in sorted(f for f in OUT.glob("*/leads.csv.gz") if f.parent.name.isdigit()):
        job=p.parent
        r=checked(job/"receipt.json")
        ev=pd.read_csv(job/"held_rows.csv")
        tr=pd.read_csv(job/"training_rows.csv")
        assert len(ev)==r["held_windows"]
        g=r["held_group"]
        assert set(ev.group)=={g} and g not in set(tr.group)
        assert not set(ev.file)&set(tr.file)
        matched=cur.iloc[ev.source_row][columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(ev[columns],matched,check_dtype=False)
        curr=tr[tr.pool.eq("current")]
        past=tr[tr.pool.eq("old")]
        for q,v in ((curr,cur),(past,old)):
            expected=v.iloc[q.source_row][columns].reset_index(drop=True)
            pd.testing.assert_frame_equal(q[columns].reset_index(drop=True),expected,check_dtype=False)
        occupied=set.union(*(set(h_curr[k]) for k in ev.source_row))
        curr_seen=set.union(*(set(h_curr[k]) for k in curr.source_row))
        old_seen=set.union(*(set(h_old[k]) for k in past.source_row))
        assert occupied.isdisjoint(curr_seen|old_seen)
        assert curr_seen.isdisjoint(old_seen)
        assert len(curr)==r["training_windows"]["current"] and len(past)==r["training_windows"]["old"]
        assert len(tr)==r["training_windows"]["mixed"]
        a,b,c=[pd.read_csv(job/f"slots_{s}.csv",header=None).to_numpy() for s in ("current","old","mixed")]
        assert all(w.shape==(384,4) and w.min()>=0 for w in (a,b,c))
        assert a.max()<len(curr) and b.max()<len(past)
        np.testing.assert_array_equal(c,np.column_stack((a[:,:2],b[:,:2]+len(curr))))
        for model,(mode,width) in METHODS.items():
            arm=job/model
            w=checked(arm/"receipt.json")
            assert w["fold_scale"]==r["fold_scale"] and w["training_windows"]==r["training_windows"][mode]
            assert w["width"]==width and w["trainable_parameters"]==sum(x.numel() for x in SpatialCorrector(width).parameters())
            fit=pd.read_csv(arm/"train.csv")
            assert fit["update"].tolist()==list(range(1,385)) and np.isfinite(fit.to_numpy()).all()
            assert fit.loc[0,"energy"]==0 and fit.loc[1,["encoder_gradient","cell_gradient","decoder_gradient"]].min()>0
            assert pd.read_csv(arm/"fixed_train.csv")["update"].tolist()==list(STEPS)
            for step in STEPS:
                trusted(arm,f"step{step}.pt")
        leads=pd.read_csv(p)
        assert set(leads.arm)=={"frozen_spatial",*METHODS} and set(leads.checkpoint)==set(STEPS)
        gk=["file","group","origin","rate","boundary","arm","checkpoint","seed"]
        assert not leads.duplicated(gk+["lead"]).any() and leads.groupby(gk).lead.nunique().eq(20).all()
        outcomes.append(leads)
        cohorts.append(dict(held_group=g,current=r["current_files"],old=r["old_files"],
                            held_windows=len(ev),old_group_window_exclusions=r["old_removals"]["group"],
                            cross_frame_exclusions=r["old_removals"]["frame"]+r["current_removals"]["frame"]))
    joined=pd.concat(outcomes,ignore_index=True)
    assert joined.groupby("arm").size().eq(52*20*len(STEPS)).all() and len(cohorts)==7
    assert {x["held_group"] for x in cohorts}==set(map(int,cur.group.unique()))
    return cohorts


def verify_figures():
    fig=OUT/"figures"
    checked(fig/"receipt.json")
    q=pd.read_csv(fig/"curves.csv")
    assert q.groupby(["checkpoint","rate","arm"]).lead.nunique().eq(20).all()
    assert len(list(fig.glob("*.png")))==6
    for p in fig.glob("*.png"):
        with Image.open(p) as im:
            assert im.size==(1500,600)


def run():
    r=checked(OUT/"receipt.json")
    assert r["code"]==filestamp(HERE/"train_coverage.py")
    assert r["data_code"]==filestamp(HERE/"coverage_data.py")
    assert r["protocol"]==filestamp(HERE/"PROTOCOL.md")
    checked(OUT/"comparison"/"receipt.json")
    verify_figures()
    folds=verify_data()
    d=dict(folds=folds,seed=42,checkpoint_updates=list(STEPS),trained_heads=35,optimizer_updates=35*384,
           held_windows=sum(x["held_windows"] for x in folds),new_native_denoises=0,new_confirmation_opened=0,
           scripts={f:filestamp(HERE/f) for f in ("verify_coverage.py","assess_coverage.py","train_coverage.py","coverage_data.py")})
    (HERE/"verification.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d,indent=2,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
