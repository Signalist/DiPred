"""Localize changes from the learned state branch and the finetuned direct readout."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .foil_archive import part
from .local_pulse_credit import Trajectory
from .reflected_residual_training import Reference
from .score_patch_coefficients import as_matrix
from .signed_field_recurrence import UNIT
from .single_window_lead_transfer import METRICS
from .single_window_residual import FRAMES, checkpoint, measures
from .single_window_ridge_transfer import TAG as FIRST, digest
from .single_window_split_origins import TAG as ORIGINS
from .single_window_supervised_state import PRIMARY, TAG as TRAIN, load_state
from .single_window_supervised_state_transfer import TAG as PRIOR, paired
from .single_window_transport_tangent import TAG as FIXED
from .single_window_transport_transfer import registered_cases
from .train_signed_field import R

TAG = "single_window_supervised_state_factorial"
ARMS = ("initial_readout", "learned_readout", "initial_with_state", PRIMARY, "state_history_permuted")
PAIRS = (("learned_readout","initial_readout"),("initial_with_state","initial_readout"),
         (PRIMARY,"learned_readout"),(PRIMARY,"initial_with_state"),
         (PRIMARY,"state_history_permuted"))
DYNAMIC_READOUT = ("level.weight","level.bias","change.weight","stencil")
PERMUTED = tuple(torch.randperm(FRAMES,generator=torch.Generator().manual_seed(106)).tolist())


@torch.no_grad()
def variants(seed,initial):
    fitted=load_state(PRIMARY,seed)
    readout=copy.deepcopy(fitted)
    readout.state_encoder[-1].weight.zero_()
    readout.state_encoder[-1].bias.zero_()
    readout.transition.zero_()
    same=copy.deepcopy(fitted)
    anchor=copy.deepcopy(readout)
    fresh={key:initial[key] for key in DYNAMIC_READOUT}
    for model in (same,anchor):
        model.load_state_dict(fresh,strict=False)
    return {"initial_readout":anchor,"learned_readout":readout,"initial_with_state":same,PRIMARY:fitted}


@torch.inference_mode()
def run():
    baseline=R/f"{PRIOR}_windows.csv.gz"
    receipt=R/f"{PRIOR}_verification.json"
    recorded=json.loads(receipt.read_text())
    assert sha(baseline)==recorded["output"]
    initial_path=checkpoint("frame_spatial",0,FIXED)
    fit=json.loads((R/f"{TRAIN}_verification.json").read_text())
    assert sha(initial_path)==fit["initial"]
    initial=torch.load(initial_path,map_location="cpu")["model"]
    old=pd.read_csv(baseline).query("arm == @PRIMARY")
    models={int(seed):variants(int(seed),initial) for seed in fit["weights"]}
    native=Native()
    first=json.loads((R/f"{FIRST}_verification.json").read_text())["input_digests"]
    rest=json.loads((R/f"{ORIGINS}_verification.json").read_text())["inputs"]
    inputs={(file,0):value for file,value in first.items()}
    inputs.update({(row["file"],row["origin"]):{k:row[k] for k in ("prefix","future")} for row in rest})
    output, calls=[],0
    for case in registered_cases():
        file,origin=case["file"],case["start"]
        data=part(case,origin,2*FRAMES)
        h,y=data[:,:,:FRAMES].contiguous(),data[:,:,FRAMES:]
        assert inputs[(file,origin)]==dict(prefix=digest(h),future=digest(y))
        with Trajectory(native) as trace:
            b,_=trace.issue(Reference(None),None,h,0)
        assert trace.calls==4
        calls+=trace.calls
        for seed,group in models.items():
            trained=group[PRIMARY]
            design,encoded=trained.inputs(native,h,b)
            estimates={arm:b+UNIT*model.decode(design,encoded)[0] for arm,model in group.items()}
            changed=encoded.clone()
            s=4*trained.low.shape[1]
            stop=6*trained.low.shape[1]
            changed[...,s:stop]=encoded[:,PERMUTED,:,s:stop]
            estimates["state_history_permuted"]=b+UNIT*trained.decode(design,changed)[0]
            assert set(estimates)==set(ARMS)
            old_case=old[(old.file==file)&(old.origin==origin)&(old.seed==seed)]
            assert len(old_case)==1
            for arm,value in estimates.items():
                stats={k:v.item() for k,v in measures(value,y).items()}
                if arm==PRIMARY:
                    np.testing.assert_allclose(old_case[list(METRICS)],[[stats[m] for m in METRICS]],rtol=1.e-6,atol=1.e-11)
                low=as_matrix(value-y).transpose(2,3) @ trained.low
                low=low-low.mean(dim=1,keepdim=True)
                output.append(dict(dataset=case["dataset"],file=file,origin=origin,condition=case["re"],seed=seed,arm=arm,
                                   **stats,low_mse=low.square().mean().item()))
    table=pd.DataFrame(output)
    dest=R/f"{TAG}_windows.csv.gz"
    table.to_csv(dest,index=False)
    report=paired(table,PAIRS,(*METRICS,"low_mse"))
    report.to_csv(R/f"{TAG}_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)),protocol=sha(PROTOCOL),backbone=sha(CHECKPOINT),replay=sha(receipt),
             output=sha(dest),initial=sha(initial_path),frames=FRAMES,calls=calls,permutation=PERMUTED,
             scope="Prespecified numerical interventions on already evaluated foil trajectories."),indent=2)+"\n")
    print(report.query('metric in ["mse","low_mse"]').round(5).to_string(index=False))


if __name__=="__main__":
    run()
