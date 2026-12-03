"""Evaluate frozen moving coefficient models on the previously registered external airfoil archive."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import Native,sha
from .foil_archive import part
from .frozen_moving_patch import RECEIPT,SEEDS,identity
from .moving_patch_state import ARMS,COMPARISONS,MovingPatchState,paths
from .reflected_residual_training import Reference
from .score_patch_tracking import summarize,tracking_metrics
from .score_signed_field import evaluate
from .train_signed_field import R,load
from .train_source_patch_chart import load as load_chart

TAG="frozen_moving_patch_external"
REGISTRATION=R/(TAG+"_registration.json")
AMENDMENT=R/(TAG+"_batch_amendment.json")
PREVIOUS=R/"simple_res_external_long_freeze.json"
INPUTS=R/"simple_res_external_long_inputs.csv"
HORIZON=800


def registration():
    historical=json.loads(RECEIPT.read_text())
    assert historical==identity()
    archive=json.loads(PREVIOUS.read_text())
    return dict(historical_freeze=sha(RECEIPT),archive_freeze=sha(PREVIOUS),inputs=sha(INPUTS),code=sha(Path(__file__)),
                model_digests=historical["model_digests"],files=[r["file"] for r in archive["cases"]],
                starts=[0],horizon=HORIZON,
                access_history="Frozen project archive of 16 other airfoil records. These files were previously used "
                               "to compare earlier Correctors. This candidate used none for training or model selection.")


def freeze():
    spec=registration()
    with REGISTRATION.open("x") as handle:
        json.dump(spec,handle,indent=2)
        handle.write("\n")
    print("frozen external",sha(REGISTRATION),flush=True)


def digest(field):
    return hashlib.sha256(field.cpu().contiguous().numpy().tobytes()).hexdigest()


class Archive:
    def __init__(self):
        spec=json.loads(PREVIOUS.read_text())
        hashes=pd.read_csv(INPUTS).set_index("file")
        self.rows,self.fields=[],{}
        for entry in spec["cases"]:
            file=entry["file"]
            prefix=part(entry,0,20)
            target=part(entry,20,960)
            assert digest(prefix)==hashes.loc[file,"prefix"] and digest(target)==hashes.loc[file,"future960"]
            self.fields[file]=torch.cat((prefix,target[:,:,:HORIZON]),dim=2).cpu()
            self.rows.append(dict(file=file,re=entry["re"],start=0))
        assert len(self.fields)==len(self.rows)==16

    def load(self,rows,horizon):
        assert horizon<=HORIZON
        return torch.cat([self.fields[row["file"]][:,:,:20+horizon] for row in rows]).cuda()


def batch_amendment():
    frozen=json.loads(REGISTRATION.read_text())
    current=registration()
    assert {k:v for k,v in frozen.items() if k!="code"}=={k:v for k,v in current.items() if k!="code"}
    return dict(original_registration=sha(REGISTRATION),score_code=current["code"],batch=1,
                reason="The previous external archive scored one observation at a time. The preliminary "
                       "four-record replay did not match the archived bare DiPred rollout. Candidate output "
                       "scores were not produced. Replay every method with the original batch size.")


def amend():
    with AMENDMENT.open("x") as handle:
        json.dump(batch_amendment(),handle,indent=2)
        handle.write("\n")
    print("frozen batch amendment",sha(AMENDMENT),flush=True)


def score():
    assert json.loads(AMENDMENT.read_text())==batch_amendment()
    data=Archive()
    native=Native()
    results={}
    for seed in SEEDS:
        nets={arm:load(arm,seed,MovingPatchState,paths)[0] for arm in ARMS}
        nets["simple"]=load("simple",seed)[0]
        nets["source_spatial"]=load_chart("energy_spatial",seed)[0]
        nets["no_corrector"]=Reference(None)
        for arm in ("zero_shift","reverse_shift"):
            alternate=copy.copy(nets["propagate"])
            alternate.update=arm
            nets[arm]=alternate
        frames=[]
        metrics=tracking_metrics(nets["propagate"].basis)
        for arm,model in nets.items():
            windows = pd.concat([evaluate(native,model,data,[row],HORIZON,arm,extra_metrics=metrics)
                                 for row in data.rows],ignore_index=True)
            frames.append(windows.assign(dataset="external_archive",panel="long800",seed=seed))
            print(seed,arm,len(windows),flush=True)
        combined=pd.concat(frames,ignore_index=True)
        # Verify that the native trajectory matches the archived 960-frame evaluation.
        keys=["file","origin","t"]
        earlier=pd.read_csv(R/"simple_res_external_long_windows.csv.gz").query('arm=="no_corrector" and t<@HORIZON')
        new=combined.query('arm=="no_corrector"').set_index(keys).mse.sort_index()
        old=earlier.set_index(keys).mse.sort_index()
        assert new.index.equals(old.index)
        np.testing.assert_allclose(new,old,rtol=1.e-5,atol=1.e-8)
        path=R/f"{TAG}_{seed}_windows.csv.gz"
        combined.to_csv(path,index=False)
        results[path.name]=dict(sha256=sha(path),largest_native_mse_difference=(new-old).abs().max(),
                                sample_denoiser_calls=len(combined)*4)
    summarize(SEEDS,TAG,COMPARISONS)
    assets=dict(registration=sha(REGISTRATION),batch_amendment=sha(AMENDMENT),results=results)
    (R/(TAG+"_verification.json")).write_text(json.dumps(assets,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("freeze","amend","score"))
    args=parser.parse_args()
    if args.task=="freeze":
        freeze()
    elif args.task=="amend":
        amend()
    else:
        score()
