"""Reapply precommitted weights on existing already-scored numerical validation originals."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from blend_data import HERE, REQUIRED, issue_source, load_issued
from blend_state_model import ARMS, BASE, build
from dataset_v5 import LOCAL, ROOT
from fit_blend import OUT as FIT, SEEDS, STEPS, score_one, simple_fixed
from fit_dynamic import setup
from fit_history_action import NAME, OUT as HISTORY, history_batch
from fit_phase import GZIP, save, trusted
from fit_sign_controls import ARMS as CONTROLS, OUT as SIGN, variants
from kinematics_data import digest
from preflight_sim_source import protected, read
from prepare_members import hash_array
from score_blend import action_summary, file_view

OUT=HERE/"simulation_replay"
CACHE=LOCAL/"staged_blend_state"
KNOWN=ROOT/"unified_sim_validation_point.csv.gz"


def identify():
    old=pd.read_csv(KNOWN,low_memory=False)
    old=set(old[["domain","file"]].itertuples(index=False,name=None))
    manifest=ROOT/"sim_validation_cache.json"
    detail=json.loads(manifest.read_text())
    records=detail["records"]
    assert len(records)==60 and len(old)>=28 and detail["sampler"]==[99,66,33,0]
    assert all((m["domain"],m["file"]) in old for m in records)
    original=set()
    fingerprints=set()
    identity={}
    for kind in ("source","development"):
        rows,raw,stamp=load_issued(kind)
        original.update(rows[["domain","file"]].itertuples(index=False,name=None))
        fingerprints.update(protected((raw["x"],raw["y"])))
        identity[kind]=stamp
    retained,discard,fields=[],[],{k:[] for k in REQUIRED}
    for meta in records:
        domain,file=meta["domain"],meta["file"]
        cache=LOCAL/"sim_validation"/meta["cache"]
        data=read(cache,meta)
        for j,o in enumerate(meta["origins"]):
            v={k:data[k][j].contiguous() for k in REQUIRED}
            content=protected((v["x"][None],v["y"][None]))
            overlap=len(content.intersection(fingerprints))
            base=dict(domain=domain,panel="opened_simulation",file=file,rate=meta["rate"],origin=o,member=0,
                      dt=meta["dt"],phase="previously_opened_simulation",role="development",stratum="registered",
                      input_sha256=hash_array(v["x"]),target_sha256=hash_array(v["y"]),fold=-2,
                      cache=cache.name,cache_sha=meta["sha256"],matching_frames=overlap)
            if overlap or (domain,file) in original:
                discard.append(dict(**base,prior_original=(domain,file) in original))
                continue
            retained.append(base)
            for k in REQUIRED:
                fields[k].append(v[k])
    full=pd.DataFrame(retained)
    assert len(full) and not full[["domain","file","origin","rate"]].duplicated().any()
    chosen=([*retained[0], "prior_original"])
    pd.DataFrame(discard,columns=chosen).to_csv(OUT/"excluded.csv",index=False)
    return full,{k:torch.stack(v) for k,v in fields.items()},dict(
        identity,manifest=digest(manifest),previous_scores=digest(KNOWN),native=detail["DiPred"])


def cache_issued():
    OUT.mkdir(exist_ok=True)
    local=CACHE/"sim_replay.pt"
    cache=OUT/"issue"
    cache.mkdir(exist_ok=True)
    if local.is_file() and (cache/"receipt.json").exists():
        receipt=trusted(cache,"registered.csv.gz")
        assert receipt["pack_sha"]==digest(local)
        return pd.read_csv(cache/"registered.csv.gz",low_memory=False),torch.load(local,map_location="cpu",weights_only=True)
    rows,raw,identity=identify()
    fields=issue_source(rows,raw)
    p=local.with_suffix(".part")
    torch.save(fields,p)
    p.replace(local)
    rows.to_csv(cache/"registered.csv.gz",index=False,compression=GZIP)
    save(cache,source=identity,files=rows[["domain","file"]].drop_duplicates().shape[0],windows=len(rows),
         pack_sha=digest(local),new_native_denoises=0,new_confirmation_opened=0)
    return rows,fields


def run(seeds):
    folder=OUT/"results"
    folder.mkdir(exist_ok=True,parents=True)
    rows,raw=cache_issued()
    p=build(raw)
    h=history_batch(raw)
    v=variants(p)
    y=raw["y"].cuda()
    ix=np.arange(len(rows))
    preds,actions,weights=[],[],{}
    for seed in seeds:
        fit=FIT/str(seed)/"deployment"
        control=SIGN/str(seed)/"deployment"
        history=HISTORY/str(seed)/"deployment"/"fit"
        for stage in STEPS:
            for arm in ARMS:
                score_one(preds,actions,rows,p,y,ix,arm,stage,seed,fit/arm)
            special=[(NAME,h,history),*((k,v[k],control/k) for k in CONTROLS)]
            for arm,q,latest in special:
                one,aux=[],[]
                score_one(one,aux,rows,q,y,ix,"signed",stage,seed,latest)
                preds.extend({**item,"arm":arm} for item in one)
                actions.extend(x.assign(arm=arm) for x in aux)
            a=json.loads((fit/"definition.json").read_text())
            for b in (BASE,"history","native_staged"):
                score_one(preds,actions,rows,p,y,ix,b,stage,seed)
            simple_fixed(raw,rows,p,y,ix,(a["source_constant"],a["source_lead"]),seed,preds,stage)
        weights[str(seed)]=dict(fit=digest(fit/"receipt.json"),signed_context=digest(control/"receipt.json"),
                                 history=digest(history.parent/"receipt.json"))
    raw_points=pd.DataFrame(preds)
    raw_points.to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
    measured=file_view(raw_points)
    measured.to_csv(folder/"file_metrics.csv.gz",index=False,compression=GZIP)
    measured.groupby(["domain","arm","seed","checkpoint","rate"]).mse.mean().reset_index().to_csv(
        folder/"absolute.csv",index=False)
    action_summary(pd.concat(actions,ignore_index=True),folder)
    save(folder,code=digest(Path(__file__)),protocol=digest(HERE/"SIM_REPLAY_PROTOCOL.md"),seeds=list(seeds),
         issued=digest(OUT/"issue"/"receipt.json"),excluded=digest(OUT/"excluded.csv"),
         weights=weights,used_only_previously_opened_data=True,new_native_denoises=0,new_confirmation_opened=0)
    print(measured.query('checkpoint==480 and rate=="pooled"').groupby(["domain","arm"]).mse.mean().unstack().to_string())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",nargs="+",choices=SEEDS,type=int,default=list(SEEDS))
    cli.add_argument("--issue-only",action="store_true")
    args=cli.parse_args()
    setup()
    if args.issue_only:
        cache_issued()
    else:
        run(tuple(dict.fromkeys(args.seeds)))
