"""Isolate source-origin coverage from response-head capacity and optimizer budget."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT, groups
from .feedback_factor_swap import PULSES
from .fixed_norm_future_residual import build
from .matched_full_score import load
from .parent_innovation_denoising_score import gain_difference
from .signed_child_response import BATCH, H, R, RESPONSE_FLOOR, collect, fit, score

TAG = "phase_coverage_response"
STEPS = 640
ARMS = ("dense", "spread", "sparse")
SPARSE = (0, 4, 400, 404)
DENSE = tuple(sorted((*SPARSE, *map(int,np.rint(np.linspace(20,380,20))))))
SPREAD = tuple(DENSE[i] for i in np.rint(np.linspace(0,len(DENSE)-1,4)).astype(int))
HELD_TIME = (624, 648)
SOURCE_MIN = HELD_TIME[-1]+20+H


def cases(data):
    all_cond = sorted(set(row["re"] for row in data.rows))
    held = sorted(map(float,all_cond[2::3]))
    manifest, omitted = [], []
    for info in data.rows:
        file = info["file"]
        if data.arrays[file].shape[1]<SOURCE_MIN:
            omitted.append(file)
            continue
        starts = SPARSE if info["re"] in held else (*DENSE,*HELD_TIME)
        for start in starts:
            kind = "held_re" if info["re"] in held else "same_file_later" if start in HELD_TIME else "train"
            manifest.append(dict(info,start=start,kind=kind,sparse=start in SPARSE,spread=start in SPREAD))
    assert len(DENSE)==24 and len(set(DENSE))==24 and SPARSE[-1]+20+H<=HELD_TIME[0]
    assert set(SPARSE)<=set(DENSE) and set(SPREAD)<=set(DENSE)
    return manifest, held, omitted


def selection(keys, arm):
    # Every arm has equal-size sampling groups in the same file order. Repeating
    # rows in the controls preserves the same random file and forecast lead.
    field = "sparse" if arm=="sparse" else "spread" if arm=="spread" else None
    layout, files = [], []
    train = keys[keys.kind.eq("train")]
    for _, time in train.groupby("t",sort=True):
        fixed, ordering = [], []
        for file, rows in time.groupby("file",sort=True):
            subset = rows if field is None else rows[rows[field]]
            assert len(subset)==(24 if field is None else 4)
            fixed.extend(subset.index.to_list()*(len(DENSE)//len(subset)))
            ordering.extend([file]*len(DENSE))
        layout.append(torch.tensor(fixed,device="cuda"))
        files.append(ordering)
    return layout, files


def attach(keys, manifest):
    table = pd.DataFrame(manifest)[["file","start","kind","sparse","spread"]].rename(columns={"start":"origin"})
    return keys.merge(table,on=["file","origin"],how="left",validate="many_to_one",sort=False)


def evaluate(native, core, readers, source_keys, source_bank, dev_keys, dev_bank):
    tasks = [("dev",dev_keys,dev_bank)]
    masks = (("held_re",source_keys.kind.eq("held_re")),
             ("same_file_later",source_keys.kind.eq("same_file_later")),
             ("fit_common",source_keys.kind.eq("train") & source_keys["sparse"]))
    for role, mask in masks:
        rows = torch.tensor(source_keys.index[mask].to_list(),device="cuda")
        tasks.append((role,source_keys.loc[mask].reset_index(drop=True),tuple(v[rows] for v in source_bank)))
    outputs, budgets = [], {}
    for role,k,b in tasks:
        d,budgets[role] = score(native,core,readers,b,k,role,arms=ARMS,reverse_output=False)
        outputs.append(d.replace({"mode":{"reverse_ordered":"reverse_dense"}}))
    return pd.concat(outputs), budgets


def summarize(result):
    pairs = [("dense","none"),("spread","none"),("sparse","none"),("reverse_dense","none"),("oracle","none"),
             ("dense","sparse"),("dense","spread"),("spread","sparse"),("dense","reverse_dense")]
    times = pd.concat((result.assign(window="all"),result.assign(window=result.t.astype(str))))
    outputs = []
    for (role,window), group in times.groupby(["role","window"]):
        values = group.groupby(["condition","file","mode"]).mse.mean().unstack("mode")
        for candidate,control in pairs:
            q=(-values).assign(field_energy=values[control])
            outputs.append(dict(role=role,window=window,candidate=candidate,control=control,
                                **gain_difference(q,candidate,control)))
    scores=pd.DataFrame(outputs)
    scores.to_csv(R/f"{TAG}_paired.csv",index=False)
    geometry=result.groupby(["role","mode","condition","file"])[["cosine","dose"]].mean().groupby(level=[0,1,2]).mean()
    geometry=geometry.groupby(level=[0,1]).mean()
    geometry.to_csv(R/f"{TAG}_geometry.csv")
    print(scores.query('window=="all"').round(6).to_string(index=False),flush=True)
    print(geometry.round(6).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--resume",action="store_true",help="score existing completed training checkpoints")
    args=p.parse_args()
    native=Native()
    core,digest,_=load(native,"independent",args.seed)
    core.requires_grad_(False)
    source=Episodes("dipred","fit")
    manifest,held,omitted=cases(source)
    ordered_samples=list(groups(manifest,BATCH))
    keys,bank,source_budget=collect(native,core,source,"fit",case_batches=ordered_samples,omitted=omitted)
    keys=attach(keys,manifest)
    assert keys.kind.notna().all() and set(keys[keys.kind.eq("held_re")].condition)==set(held)
    split_refs={}
    indices={}
    for arm in ARMS:
        indices[arm],split_refs[arm]=selection(keys,arm)
    assert split_refs["dense"]==split_refs["spread"]==split_refs["sparse"]
    cfg=dict(seed=args.seed,core=digest,backbone=sha(CHECKPOINT),code=sha(Path(__file__)),
             trainer=sha(Path(__file__).with_name("signed_child_response.py")),steps=STEPS,batch=BATCH,
             sparse=SPARSE,spread=SPREAD,dense=DENSE,time_holdout=HELD_TIME,held_re=held,source=source_budget,
             response_floor=RESPONSE_FLOOR,same_training_files_by_update=True,training_calls_per_arm=8*BATCH*STEPS)
    readers = {}
    evaluation_code = cfg["code"]
    if args.resume:
        origins = set()
        for arm in ARMS:
            path = ROOT/"weights"/f"{TAG}_{args.seed}_{arm}_resume.pt"
            saved = torch.load(path,map_location="cpu")
            previous = saved["config"]
            assert previous["arm"]==arm and saved["curve"][-1]["step"]==STEPS
            assert saved["curve"][-1]["calls"]==cfg["training_calls_per_arm"]
            assert all(previous[k]==v for k,v in cfg.items() if k!="code")
            origins.add(previous["code"])
            initial,_,_=build(native,args.seed,"ordered")
            initial.read.load_state_dict(saved["reader"])
            readers[arm] = initial.read.eval()
        assert len(origins)==1
        cfg["code"] = origins.pop()
    else:
        for arm in ARMS:
            readers[arm] = fit(native,core,bank,indices[arm],args.seed,arm,cfg,tag=TAG,steps=STEPS,reverse_output=False)
    dev=Episodes("dipred","dev")
    dev_keys,dev_bank,dev_budget=collect(native,core,dev,"dev")
    results,costs=evaluate(native,core,readers,keys,bank,dev_keys,dev_bank)
    pd.DataFrame(manifest)[["file","re","start","kind","sparse","spread"]].to_csv(R/f"{TAG}_{args.seed}_starts.csv",index=False)
    (R/f"{TAG}_{args.seed}_budget.json").write_text(json.dumps(dict(**cfg,evaluation_code=evaluation_code,dev=dev_budget,evaluation_calls=costs),
                                                               indent=2)+"\n")
    results.to_csv(R/f"{TAG}_files.csv.gz",index=False)
    summarize(results)
