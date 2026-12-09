"""Reissue the published strong hidden reference on its actual measured held windows."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from crosslead_hidden import model_inputs
from data_band import MatchedWindows
from fit_hidden import ROOT, load, prediction, read_fields
from fit_horizon_state import save_receipt
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS


HERE=Path(__file__).resolve().parent
OUT=HERE/"strong_hidden_replay"
FOLD_KEYS=["scope","file","boundary","rate"]
CACHE=Path(os.environ.get("DIPRED_MATCHED_GENERATOR_CACHE","/tmp/dipred-matched-generator-support-v1"))
REPLAY_STEP=960


def full_frames(panel_data, indices=None):
    x,y=(panel_data[k] for k in ("x","y"))
    if indices is not None:
        x,y=x[indices],y[indices]
    fields=torch.cat((x,y),dim=2).transpose(1,2).flatten(0,1).cpu().contiguous().numpy()
    return {hashlib.sha256(s.tobytes()).hexdigest() for s in fields}


def run():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dataset=MatchedWindows()
    archive=HiddenArchive()
    source=ROOT/"fits"/"measured_42"
    receipt=json.loads((source/"receipt.json").read_text())
    reference=source/"physical_leads.csv.gz"
    assert sha_file(reference)==receipt["products"]["physical_leads.csv.gz"]
    old=pd.read_csv(reference,low_memory=False)
    old=old.query('scope=="measured_original" and arm=="hidden_aligned" and checkpoint==@REPLAY_STEP and seed==42')
    outputs=[]; notes=[]; replay={}
    for j,_ in enumerate(FOLDS):
        a,b,panels,pairing,*_=dataset.fold(j)
        selected=matched_ids(pairing,len(a.data["rows"]))["measured"]
        span=a.data["rows"].iloc[selected]
        src=full_frames(a.data,selected)
        targets=[p for p in panels if p.scope=="measured_original"]
        assert len(targets)==1
        p=targets[0]
        held=p.data["rows"]
        assert not set(span.file)&set(held.file)
        assert not set(span.group)&set(held.group)
        assert not src&full_frames(p.data)
        checkpoint=source/str(j)/"hidden_aligned"
        assert sha_file(checkpoint/"receipt.json")==receipt["fits"][f"{j}/hidden_aligned"]
        norm=source/str(j)/"scales.pt"
        assert sha_file(norm)==receipt["scales"][str(j)]
        scale=tuple(tuple(q.cuda() for q in v) for v in torch.load(norm,map_location="cpu",weights_only=True))
        lawful=model_inputs(read_fields(p,archive),scale)["hidden_aligned"]
        net=load(checkpoint,REPLAY_STEP)
        d,_,_=prediction(net,lawful,"hidden_aligned")
        forecast=p.base().cpu()+d
        assert not d[:,:,0].any()
        identifiers=held[["file","boundary","rate"]].assign(scope=p.scope)
        origin=tensor_keys(p.data["x"])
        assert len(origin)==len(set(origin))
        replay[str(j)]=dict(rows=identifiers.to_dict("records"),history_sha256=origin,forecast=forecast)
        physical=(forecast-p.data["y"].cpu()).square().mean((1,3,4))
        rows=identifiers.loc[identifiers.index.repeat(20)].reset_index(drop=True)
        rows=rows.assign(lead=np.tile(np.arange(1,21),len(p.data["x"])),mse=physical.numpy().reshape(-1),fold=j)
        n=span.groupby("group").size().to_dict()
        checks=dict(fold=j,fit_windows=len(span),fit_files=span.file.nunique(),fit_groups=sorted(map(int,span.group.unique())),
                    fit_group_windows={str(k):v for k,v in n.items()},held_windows=len(held),held_files=held.file.nunique(),
                    held_groups=sorted(map(int,held.group.unique())),
                    checkpoint=sha_file(checkpoint/f"step{REPLAY_STEP}.pt"),scales=sha_file(norm))
        outputs.append(rows)
        notes.append(checks)
        print("Strong hidden replay",j,checks["fit_windows"],len(held),flush=True)
    persisted=pd.concat(outputs,ignore_index=True)
    keys=FOLD_KEYS+["lead"]
    registered=old.merge(persisted,on=keys,suffixes=("_registered","_replayed"),validate="one_to_one")
    assert len(registered)==len(old)==len(persisted)
    np.testing.assert_allclose(registered.mse_registered,registered.mse_replayed,atol=2e-8,rtol=2e-5)
    current=pd.read_csv(HERE/"fit"/"leads.csv.gz",low_memory=False)
    case=current.query('scope=="measured_original" and reference=="strong" and role=="held" and checkpoint==384 and arm=="base"')
    matched=case[FOLD_KEYS+["lead","mse"]].merge(persisted,on=keys,suffixes=("_direct","_hidden"),validate="one_to_one")
    assert len(matched)==len(case)==len(persisted)
    OUT.mkdir(exist_ok=True)
    registered[keys+["mse_registered","mse_replayed"]].to_csv(OUT/"real_physical_leads.csv",index=False)
    matched.to_csv(OUT/"frozen_and_published.csv",index=False)
    CACHE.mkdir(exist_ok=True,parents=True)
    hold=CACHE/"released_hidden_measured42_step960.pt"
    torch.save(replay,hold)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),registered=sha_file(source/"receipt.json"),
                 capture=sha_file(RECORD/"receipt.json"),outputs=len(persisted),folds=notes,cached=hold.name,
                 forecast_only_cache=sha_file(hold),
                 maximum_replay_mse_delta=float((registered.mse_registered-registered.mse_replayed).abs().max()),
                 max_complete_frame_overlap=0,new_native_denoises=0,new_confirmation_opened=0)
    print("Frozen hidden replay parity",float((registered.mse_registered-registered.mse_replayed).abs().max()),flush=True)


if __name__=="__main__":
    run()
