"""Generate motion increments for held Reynolds groups and bind the frozen full-state forecasts."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cylinder_data import BASE, HERE as PREVIOUS, read
from fit_cylinder_state import OUT, SNAPSHOTS, normalization, predict, restore, schedule, train_model, verify_clock
from fit_material import set_device
from kinematics_data import digest
from motion_controls import RESULTS as MOTION, SEEDS, fit_magnitude, transformed

HERE = Path(__file__).resolve().parent
CROSSFIT = HERE/"crossfit"
CACHE = Path(os.environ.get("DIPRED_CORRECTION_CONFIDENCE_CACHE","/tmp/dipred-correction-confidence"))
FOLDS = ((2625,6281),(3562,7125),(4406,9843),(5343,))
STATES = {"support":"motion_support","pure_motion":"native_k4"}


def canonical(mode, seed):
    root = OUT/str(seed)
    original = json.loads((root/"receipt.json").read_text())
    assert original["archive"] == digest(PREVIOUS/"data_receipt.json")
    if mode=="support":
        return restore(STATES[mode],SNAPSHOTS[-1],root,original),{}
    stamps = json.loads((MOTION/"receipt.json").read_text())
    arm = STATES[mode]
    reference = stamps["parameters"]["motion_only"][str(seed)]
    mult = {int(k):v for k,v in stamps["input_scale"].items()}
    return restore(arm,SNAPSHOTS[-1],MOTION/"motion_only"/str(seed),{"heads":{arm:reference}}),mult


def state_input(bank,table,mode,scale):
    actual = {k:v for k,v in bank.items() if k!="y"}
    return actual if mode=="support" else transformed(actual,table,"motion_only",scale)


def subset(bank, mask):
    return {k:v[mask] for k,v in bank.items()}


def store(name, data):
    target = CACHE/f"{name}.pt"
    scratch = target.with_suffix(f".{os.getpid()}.part")
    torch.save(data,scratch)
    scratch.replace(target)
    return digest(target)


def generate():
    set_device()
    CACHE.mkdir(parents=True,exist_ok=True)
    CROSSFIT.mkdir(exist_ok=True)
    panels = list(read())
    _, bank, index = panels[0]
    assert set(index.group)==set(v for fold in FOLDS for v in fold)
    assert len(index)==224 and index.file.nunique()==28
    fit_table = []
    claims,inventory = {},[]
    all_sets = {panel:{} for panel,_,_ in panels}
    for mode,arm in STATES.items():
        claims[mode] = {}
        for seed in SEEDS:
            frozen,source_scale = canonical(mode,seed)
            full = {}
            for panel,point,table in panels:
                if panel!="fit":
                    verify_clock(table,point)
                ctx = state_input(point,table,mode,source_scale)
                full[panel] = (predict(frozen,ctx,table,arm)-point[BASE]).cpu()
            for panel,point,_ in panels:
                all_sets[panel][f"{mode}_{seed}"] = full[panel]
            cross = torch.zeros_like(full["fit"])
            filled = np.zeros(len(index),dtype=bool)
            folds = {}
            for j,groups in enumerate(FOLDS,1):
                select = index.group.isin(groups).to_numpy()
                rest = index.loc[~select].reset_index(drop=True)
                some = index.loc[select].reset_index(drop=True)
                assert set(rest.group).isdisjoint(set(some.group))
                assert set(rest.file).isdisjoint(set(some.file))
                assert not filled[select].any() and some.file.nunique()*8==len(some)
                target = subset(bank,~select)
                local_scale = fit_magnitude(target,rest) if mode=="pure_motion" else {}
                _,norm = normalization(target,rest)
                legal = state_input(target,rest,mode,local_scale)
                fitted = dict(legal,y=target["y"])
                order = schedule(rest,seed,SNAPSHOTS[-1])
                root=CROSSFIT/mode/str(seed)/f"fold{j}"
                root.mkdir(exist_ok=True,parents=True)
                record=train_model(fitted,rest,arm,order,seed,norm,root)
                learner=restore(arm,SNAPSHOTS[-1],root,{"heads":{arm:record}})
                held=subset(bank,select)
                ctx = state_input(held,some,mode,local_scale)
                d=predict(learner,ctx,some,arm)-held[BASE]
                cross[select] = d.cpu()
                filled[select]=True
                folds[str(j)] = dict(record,fit_files=rest.file.nunique(),held_files=some.file.nunique(),
                                     fit_groups=sorted(set(rest.group)),held_groups=list(groups),
                                     draws=hashlib.sha256(np.stack(order).tobytes()).hexdigest(),motion_scale=local_scale)
                id_records=some[["file","rate","boundary","group","member","origin"]].to_dict("records")
                inventory.extend(dict(row,mode=mode,seed=seed,fold=j) for row in id_records)
                print(mode,seed,"held groups",list(groups),"out-of-fold windows",len(some),flush=True)
            assert filled.all()
            all_sets["fit"][f"{mode}_{seed}_oof"]=cross
            claims[mode][str(seed)] = folds
            for dest,delta in (("in_fit",full["fit"]),("out_of_fold",cross)):
                e=bank["y"].cpu()-bank[BASE].cpu()
                proposed=(e-delta).square().mean((1,3,4))
                obs_error=e.square().mean((1,3,4))
                out_table=index[["panel","role","domain","rate","group","file","origin","boundary","member"]].copy()
                for i in range(20):
                    fit_table.append(out_table.assign(lead=i+1,mode=mode,seed=seed,source=dest,
                        physical_mse=proposed[:,i].numpy(),center_mse=obs_error[:,i].numpy()))
    papers={}
    for panel,point,table in panels:
        for v in all_sets[panel].values():
            assert v.shape==point["x"].shape and v.isfinite().all()
        papers[panel]=dict(windows=len(table),files=table.file.nunique(),tensors=list(all_sets[panel]),
                          sha256=store(panel,all_sets[panel]))
    pd.DataFrame(inventory).to_csv(HERE/"fit_group_membership.csv",index=False)
    pd.concat(fit_table,ignore_index=True).to_csv(HERE/"fit_exposure_leads.csv.gz",index=False)
    receipt=dict(code=digest(Path(__file__)),source_archive=digest(PREVIOUS/"data_receipt.json"),
                 source_motion=digest(MOTION/"receipt.json"),full_motion={str(k):digest(OUT/str(k)/"receipt.json") for k in SEEDS},
                 group_registry=digest(HERE/"fit_group_membership.csv"),seeds=list(SEEDS),folds=claims,
                 caches=papers,new_native_calls=0,independent_confirmation_opened=0)
    (HERE/"archive_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Bound all grouped motion increments",flush=True)


def read_cache():
    manifest=json.loads((HERE/"archive_receipt.json").read_text())
    assert manifest["code"]==digest(Path(__file__)) and manifest["source_archive"]==digest(PREVIOUS/"data_receipt.json")
    for panel,bank,table in read():
        p=CACHE/f"{panel}.pt"
        assert digest(p)==manifest["caches"][panel]["sha256"]
        state=torch.load(p,map_location="cpu",weights_only=True)
        assert set(state)==set(manifest["caches"][panel]["tensors"])
        yield panel,bank,table,{k:v.cuda() for k,v in state.items()}


if __name__=="__main__":
    generate()
