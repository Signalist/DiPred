"""Produce nested held-original post-fit forecast fields, keeping targets in the old cache."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_after_history import released
from blend_data import CACHE as PRIOR_CACHE, HERE as PREVIOUS, load_issued
from blend_state_model import build
from complete_nested_pairs import OUT as INDEX
from fit_blend import OUT as MAIN
from fit_dynamic import setup
from fit_history_action import OUT as HISTORY, history_batch
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from replay_sim import OUT as REPLAY

HERE=Path(__file__).resolve().parent
OUT=HERE/"issuance"
CACHE=PRIOR_CACHE/"history_anchor"
SEED=42


def data(kind):
    if kind!="simulation":
        return load_issued(kind)
    folder=REPLAY/"issue"
    saved=trusted(folder,"registered.csv.gz")
    file=PRIOR_CACHE/"sim_replay.pt"
    assert saved["pack_sha"]==digest(file)
    return pd.read_csv(folder/"registered.csv.gz"),torch.load(file,map_location="cpu",weights_only=True),digest(folder/"receipt.json")


def released_folders(fold):
    j=str(fold)
    return HISTORY/str(SEED)/j/"fit",MAIN/str(SEED)/j/"signed"


@torch.inference_mode()
def predict(p,h, where,ids):
    hist,signed=where
    return dict(h=released(h,hist,ids),s=released(p,signed,ids))


def locks(where):
    return {name:digest(q/"step480.pt") for name,q in zip(("history","signed_native"),where)}


def index_record():
    receipt=trusted(INDEX,"index.json")
    index=json.loads((INDEX/"index.json").read_text())
    assert len(index)==receipt["pairs"]==6
    answer={}
    for label,record in index.items():
        key=tuple(map(int,label.split("_")))
        old=PREVIOUS/record["path"]
        assert digest(old/"receipt.json")==record["receipt"]
        trusted(old,"draws.csv.gz")
        answer[key] = old
    return answer


def write_bundle(name,head,rows,stamp,origin):
    folder=OUT/name
    folder.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    ids=rows.index.to_numpy()
    asserts=(len(ids),2,20,32,64)
    assert len(rows)==len(head["h"]) and tuple(head["h"].shape)==tuple(head["s"].shape)==asserts
    assert torch.isfinite(head["s"]).all() and torch.isfinite(head["h"]).all()
    payload=CACHE/f"{name}.pt"
    if payload.exists() and (folder/"receipt.json").exists():
        published=trusted(folder,"roster.csv.gz")
        assert published["source_stamp"]==stamp and published["payload_sha"]==digest(payload)
        return
    part=payload.with_suffix(".part")
    torch.save(dict(h=head["h"],s=head["s"],ids=torch.from_numpy(ids)),part)
    part.replace(payload)
    rows[["domain","panel","file","origin","rate","fold","input_sha256"]].to_csv(
        folder/"roster.csv.gz",index_label="row_index",compression=GZIP)
    save(folder,code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),source_stamp=stamp,
         origin=origin,payload_sha=digest(payload),windows=len(ids),new_native_denoises=0,new_confirmation_opened=0)


def load_bundle(name,stamp):
    root=OUT/name
    receipt=trusted(root,"roster.csv.gz")
    target=CACHE/f"{name}.pt"
    assert receipt["source_stamp"]==stamp and receipt["payload_sha"]==digest(target)
    rows=pd.read_csv(root/"roster.csv.gz")
    pack=torch.load(target,map_location="cpu",weights_only=True)
    assert np.array_equal(rows.row_index,pack["ids"].numpy())
    return pack,digest(root/"receipt.json")


def run(kind):
    setup()
    torch.manual_seed(SEED)
    rows,raw,stamp=data(kind)
    p,h=build(raw),history_batch(raw)
    if kind!="source":
        weights=released_folders("deployment")
        ids=np.arange(len(rows))
        write_bundle(kind,predict(p,h,weights,ids),rows.iloc[ids],stamp,dict(scope=kind,weights=locks(weights)))
        return
    pairs=index_record()
    seen=set()
    for key,base in pairs.items():
        booked=pd.read_csv(base/"draws.csv.gz").source_index.to_numpy()
        assert not rows.fold.iloc[booked].isin(key).any()
        seen.update(key)
        picked=np.flatnonzero(rows.fold.isin(key))
        weights=(base/"point_history",base/"point_signed")
        write_bundle(f"pair_{key[0]}_{key[1]}",predict(p,h,weights,picked),rows.iloc[picked],stamp,
                     dict(source_exclusion=list(key),parent=digest(base/"receipt.json"),weights=locks(weights)))
        print("frozen two-fold issuance",key,len(picked),flush=True)
    assert seen=={0,1,2,3}
    for k in range(4):
        ids=np.flatnonzero(rows.fold.eq(k))
        where=released_folders(k)
        for q in where:
            base=q.parent
            if not (base/"draws.csv.gz").exists():
                base=base.parent
            assert not rows.fold.iloc[pd.read_csv(base/"draws.csv.gz").source_index.to_numpy()].eq(k).any()
        write_bundle(f"released_{k}",predict(p,h,where,ids),rows.iloc[ids],stamp,dict(source_exclusion=[k],weights=locks(where)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kind",choices=("source","development","simulation"),default="source")
    opts=cli.parse_args()
    run(opts.kind)
