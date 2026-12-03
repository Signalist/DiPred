"""Test whether source-calibrated reliability scores can improve the same carried state."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, fields, sha
from .data import groups
from .foil_archive import part
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import load_condition
from .single_window_direction_gate import BASE, MAIN, TAG as GATE, load_gate, observations, project_direction
from .single_window_direction_gate_transfer import TAG as TRANSFER
from .single_window_lead_transfer import METRICS
from .single_window_residual import BATCH, FRAMES, checkpoint, measures, stratum_weights, summarize
from .single_window_ridge_state import reconstruction
from .single_window_ridge_transfer import TAG as FIRST, digest
from .single_window_split_origins import TAG as ORIGINS
from .single_window_stage_amplitude import source_cases
from .single_window_stage_shape import TAG as SHAPE
from .single_window_supervised_state_transfer import paired
from .single_window_transport_transfer import registered_cases
from .train_signed_field import R

TAG = "single_window_direction_calibration"
SEED = 7
ARMS = {"calibrated_direction":(MAIN,"direction"),
        "calibrated_lead":("lead_gate_recurrent","lead"),
        "calibrated_norm":("norm_gate_recurrent","norm")}
FLAT = "calibrated_fixed"
PAIRS = tuple(("calibrated_direction",a) for a in ("calibrated_lead","calibrated_norm",FLAT,"shape_decoder",MAIN,BASE))
PAIRS += tuple((a,"shape_decoder") for a in ("calibrated_lead","calibrated_norm",FLAT))
OFFSETS = (-4.,-2.,0.,2.,4.)
SCALES = (0.,1.,4.,16.,64.)


@torch.inference_mode()
def carrier(native,prior,shape,nets,sequence):
    batch,calls=observations(native,prior,shape,sequence)
    j,early,late=(batch[k] for k in ("proposal","early","late"))
    state,p,_=nets[MAIN](j,early,late)
    batch["local"]=project_direction(j,batch["vectors"],batch["inverse"])
    batch["recurrent"]=project_direction(state,batch["vectors"],batch["inverse"])
    batch["carry"]=p
    scores={FLAT:torch.zeros_like(j[...,0])}
    for arm,(name,kind) in ARMS.items():
        net=nets[name]
        actual=[torch.zeros_like(j[:,0,:,0])]
        for t in range(1,FRAMES):
            actual.append(net.gate(j[:,t],p[:,t],early[:,t],late[:,t],t,kind))
        scores[arm]=torch.stack(actual,dim=1)
    return batch,scores,calls


def apply(batch,score,scale,offset):
    if offset is None:
        return batch["local"]
    gain=(scale*score+offset).sigmoid()
    candidate=project_direction(batch["carry"]*gain[...,None],batch["vectors"],batch["inverse"])
    return batch["local"]+candidate


@torch.inference_mode()
def tune(native,prior,shape,nets,rows):
    weights=stratum_weights(rows)
    grid={arm:[(0.,None)]+[(s,b) for s in SCALES for b in OFFSETS] for arm in ARMS}
    grid[FLAT]=[(0.,None)]+[(0.,b) for b in OFFSETS]
    losses={arm:[] for arm in grid}
    calls=0
    for group in groups(rows,BATCH):
        batch,scores,n=carrier(native,prior,shape,nets,fields(group,0,2*FRAMES))
        calls+=n
        for arm,settings in grid.items():
            table=[]
            for scale,bias in settings:
                state=apply(batch,scores[arm],scale,bias)
                table.append((state-batch["target"]).square().mean((1,2,3)))
            losses[arm].append(torch.stack(table,dim=1).cpu().numpy())
    selected,entries={},[]
    for arm,batch in losses.items():
        values=weights @ np.concatenate(batch)
        index=int(values.argmin())
        selected[arm]=grid[arm][index]
        entries.extend(dict(arm=arm,scale=scale,bias=offset,held_low_mse=float(values[j]),
                            selected=j==index) for j,(scale,offset) in enumerate(grid[arm]))
    return selected,pd.DataFrame(entries),calls


@torch.inference_mode()
def append(prior,batch,scores,chosen,meta,records):
    base=batch["base"]
    proposals={arm:apply(batch,scores[arm],*choice) for arm,choice in chosen.items()}
    proposals.update(shape_decoder=batch["local"],**{MAIN:batch["recurrent"]})
    forecasts={BASE:base,**{arm:base+UNIT*reconstruction(value@prior.low.T) for arm,value in proposals.items()}}
    for arm,value in forecasts.items():
        m=measures(value,batch["truth"])
        for j,row in enumerate(meta):
            records.append(dict(**row,arm=arm,**{k:v[j].item() for k,v in m.items()}))


def keys(name,cases):
    return [dict(dataset=name,condition=r["re"],file=r["file"],origin=r["start"],seed=SEED) for r in cases]


def run():
    fit=R/f"{GATE}_verification.json"
    transfer=R/f"{TRANSFER}_verification.json"
    old=R/f"{TRANSFER}_windows.csv.gz"
    verification=json.loads(transfer.read_text())
    assert verification["output"]["windows"]==sha(old)
    receipt=json.loads(fit.read_text())
    for model in (MAIN,"lead_gate_recurrent","norm_gate_recurrent"):
        assert sha(checkpoint(model,SEED,GATE))==receipt["weights"][str(SEED)][model]
    shape_path=checkpoint("shape_decoder",0,SHAPE)
    assert sha(shape_path)==receipt["proposal"]
    shape=torch.load(shape_path,map_location="cuda")["weight"]
    native,prior=Native(),load_condition(BASE)
    nets={a:load_gate(a,SEED) for a in (MAIN,"lead_gate_recurrent","norm_gate_recurrent")}
    registry=dict(source_cases())
    chosen,selection,tune_calls=tune(native,prior,shape,nets,registry["source_selection"])
    selection.to_csv(R/f"{TAG}_selection.csv",index=False)
    print(chosen,flush=True)
    rows,source_calls,foil_calls=[],0,0
    for group,cases in registry.items():
        for subset in groups(cases,BATCH):
            batch,scores,calls=carrier(native,prior,shape,nets,fields(subset,0,2*FRAMES))
            append(prior,batch,scores,chosen,keys(group,subset),rows)
            source_calls+=calls
        print(group,len(cases),flush=True)
    first=json.loads((R/f"{FIRST}_verification.json").read_text())["input_digests"]
    later=json.loads((R/f"{ORIGINS}_verification.json").read_text())["inputs"]
    inputs={(file,0):d for file,d in first.items()}
    inputs.update({(r["file"],r["origin"]):{k:r[k] for k in ("prefix","future")} for r in later})
    for case in registered_cases():
        raw=part(case,case["start"],2*FRAMES)
        assert dict(prefix=digest(raw[:,:,:FRAMES]),future=digest(raw[:,:,FRAMES:]))==inputs[(case["file"],case["start"])]
        batch,scores,calls=carrier(native,prior,shape,nets,raw)
        append(prior,batch,scores,chosen,keys(case["dataset"],[case]),rows)
        foil_calls+=calls
    output=pd.DataFrame(rows)
    archive=output[~output.dataset.isin(registry)]
    current=archive.query("arm == @MAIN").set_index(["file","origin"]).mse.sort_index()
    previous=pd.read_csv(old).query("arm == @MAIN and seed == @SEED").set_index(["file","origin"]).mse.sort_index()
    pd.testing.assert_index_equal(current.index,previous.index)
    np.testing.assert_allclose(current,previous,rtol=1.e-6,atol=1.e-11)
    path=R/f"{TAG}_windows.csv.gz"
    output.to_csv(path,index=False)
    summary=pd.concat((summarize(output[output.dataset.isin(registry)],PAIRS),paired(archive,PAIRS,METRICS)),
                      ignore_index=True)
    summary.to_csv(R/f"{TAG}_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)),protocol=sha(PROTOCOL),backbone=sha(CHECKPOINT),frames=FRAMES,
             seed=SEED,training=sha(fit),archive=sha(transfer),output=sha(path),coefficients=chosen,
             tuning_calls=tune_calls,source_calls=source_calls,foil_calls=foil_calls,
             scope="Calibration on source-selection windows after the initial gate comparison."),indent=2)+"\n")
    print(summary.query('metric=="mse"').round(5).to_string(index=False))


if __name__=="__main__":
    run()
