"""Fit a forecast-error shape correction constrained against framewise amplitude changes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import groups
from .foil_archive import part
from .full_residual_train import atomic_save
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import TAG as PRIOR, load_condition, roles
from .single_window_endpoint import BASE, center
from .single_window_frozen_observer import state_scores
from .single_window_lead_transfer import METRICS
from .single_window_patch_transport import MODES
from .single_window_residual import BATCH, FRAMES, checkpoint, measures, origins, stratum_weights, summarize
from .single_window_ridge_state import TAG as RIDGE, reconstruction
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, TAG as FIRST, digest
from .single_window_split_origins import LOCK as SHIFTED, TAG as ORIGINS
from .single_window_stage_amplitude import AmplitudeSpace, TAG as PROBE
from .single_window_stage_linear import PENALTIES, TAG as LINEAR
from .single_window_stage_observer import WIDTH, project, trajectory_features
from .single_window_supervised_state_transfer import paired
from .single_window_transport_transfer import registered_cases
from .train_signed_field import R

TAG = "single_window_stage_shape"
ARMS = {"shape_decoder":"decoder", "shape_visible":"visible",
        "shape_clean":"clean", "shape_shifted":"shifted"}
CONTROLS = (BASE,"linear_decoder","linear_visible","linear_clean","linear_decoder_direction")
PAIRS = tuple(("shape_decoder",arm) for arm in (*[a for a in ARMS if a!="shape_decoder"],*CONTROLS))
PAIRS += tuple((arm,BASE) for arm in ARMS if arm!="shape_decoder")
LOCK = R/f"{TAG}_registration.json"


@torch.inference_mode()
def batch_features(native,prior,seq):
    h,y = seq[:,:,:FRAMES].contiguous(),seq[:,:,FRAMES:]
    raw,c,views,calls = trajectory_features(native,prior,h)
    base = raw+c
    data = {name:center(torch.cat((views["common"],views[mode]),dim=-1)) for name,mode in ARMS.items()}
    data.update(raw=center(project(raw/UNIT,prior.low)),fixed=center(project(base/UNIT,prior.low)),
                low=center(project((y-base)/UNIT,prior.low)),base=base,y=y)
    return data,calls


@torch.inference_mode()
def collect(native,prior,dataset,cases):
    blocks,calls=[],0
    for group in groups(cases,BATCH):
        batch,n = batch_features(native,prior,dataset.load(group,FRAMES))
        blocks.append({key:value.cpu() for key,value in batch.items()})
        calls += n
    assert calls==4*len(cases)
    return {key:torch.cat([row[key] for row in blocks]) for key in blocks[0]},calls


@torch.inference_mode()
def normal_equations(rows,data):
    weights=torch.as_tensor(stratum_weights(rows),device="cuda",dtype=torch.float64)
    unprojected = {arm:torch.zeros(WIDTH,WIDTH,device="cuda",dtype=torch.float64) for arm in ARMS}
    projected = {arm:torch.zeros(WIDTH*MODES,WIDTH*MODES,device="cuda",dtype=torch.float64) for arm in ARMS}
    cross = {arm:torch.zeros(WIDTH,MODES,device="cuda",dtype=torch.float64) for arm in ARMS}
    eye=torch.eye(MODES,device="cuda",dtype=torch.float64)
    for i in range(0,len(rows),BATCH):
        p=slice(i,i+BATCH)
        raw,fixed,y=(data[key][p].cuda() for key in ("raw","fixed","low"))
        span=AmplitudeSpace(raw,fixed)
        direction=span.split(y)[1].flatten(1,2).double()
        vectors=span.vectors.unflatten(-1, raw.shape[2:])
        local=weights[p]/(raw.shape[1]*raw.shape[2])
        for arm in ARMS:
            x=data[arm][p].cuda().double()
            flat=x.flatten(1,2)
            wx=flat*local[:,None,None]
            unprojected[arm] += wx.flatten(0,1).T @ flat.flatten(0,1)
            cross[arm] += wx.flatten(0,1).T @ direction.flatten(0,1)
            # The projected Gram is the energy of the response in the removed span.
            inner=torch.einsum("btpd,btspr->btsdr",x,vectors).reshape(len(raw),2*FRAMES,WIDTH*MODES)
            transformed=span.inverse @ inner
            projected[arm] += ((inner.transpose(1,2) @ transformed)*local[:,None,None]).sum(dim=0)
    result={}
    for arm in ARMS:
        gram=torch.kron(unprojected[arm],eye)-projected[arm]
        gram=.5*(gram+gram.T)
        scale=gram.diag().clamp_min(1.e-10).sqrt()
        result[arm]=(gram/(scale[:,None]*scale[None,:]),cross[arm].flatten()/scale,scale)
    return result


@torch.inference_mode()
def train(fit,held):
    equations=normal_equations(*fit)
    rows,data=held
    weights=stratum_weights(rows)
    chosen,selection={},[]
    for arm,(gram,cross,scale) in equations.items():
        identity=torch.eye(WIDTH*MODES,device="cuda",dtype=torch.float64)
        candidates=[(None,torch.zeros(WIDTH,MODES,device="cuda"))]
        for regularization in PENALTIES:
            solved=torch.linalg.solve(gram+regularization*identity,cross)/scale
            candidates.append((regularization,solved.view(WIDTH,MODES).float()))
        metrics=[]
        for i in range(0,len(rows),BATCH):
            p=slice(i,i+BATCH)
            raw,fixed,y,x=(data[k][p].cuda() for k in ("raw","fixed","low",arm))
            observer=AmplitudeSpace(raw,fixed)
            metrics.append(torch.stack([(observer.split(x@w)[1]-y).square().mean((1,2,3))
                                        for _,w in candidates],dim=1))
        losses=weights @ torch.cat(metrics).cpu().numpy()
        best=int(losses.argmin())
        chosen[arm]=candidates[best][1]
        selection.extend(dict(arm=arm,penalty=penalty,held_low_mse=float(metric),selected=i==best)
                         for i,((penalty,_),metric) in enumerate(zip(candidates,losses)))
        atomic_save(dict(arm=arm,weight=chosen[arm].cpu(),backbone=sha(CHECKPOINT)),checkpoint(arm,0,TAG))
        print(arm,selection[-len(candidates)+best],flush=True)
    pd.DataFrame(selection).to_csv(R/f"{TAG}_selection.csv",index=False)
    return chosen


@torch.inference_mode()
def append_scores(output,prior,data,weights,cohort,cases):
    amplitude=AmplitudeSpace(data["raw"],data["fixed"])
    base=data["base"]
    forecasts={arm:base+UNIT*reconstruction(amplitude.split(data[arm]@w)[1]@prior.low.T)
               for arm,w in weights.items()}
    forecasts[BASE]=base
    for arm,prediction in forecasts.items():
        metrics=measures(prediction,data["y"])
        low=state_scores(prediction,data["y"],prior.low)
        for j,row in enumerate(cases):
            output.append(dict(dataset=cohort,arm=arm,seed=0,file=row["file"],condition=row["re"],origin=row["start"],
                               **{k:v[j].item() for k,v in {**metrics,**low}.items()}))


def load_comparisons(is_foil):
    ledger=R/f"{PROBE}_verification.json"
    record=json.loads(ledger.read_text())
    path=R/f"{PROBE}_windows.csv.gz"
    assert sha(path)==record["output"]["windows"]
    category="foil" if is_foil else "source"
    return pd.read_csv(path).query("role==@category and arm in @CONTROLS").drop(columns="role"),sha(ledger)


def finalize(rows,calls,metadata,is_foil):
    tag=f"{TAG}_transfer" if is_foil else TAG
    current=pd.DataFrame(rows)
    prior,receipt=load_comparisons(is_foil)
    keys=["dataset","file","origin","arm"]
    baseline=current.query("arm==@BASE").merge(prior.query("arm==@BASE"),on=keys,suffixes=("_new","_old"),validate="one_to_one")
    assert len(baseline)==calls//4
    for metric in ("mse","lag4"):
        np.testing.assert_allclose(baseline[f"{metric}_new"],baseline[f"{metric}_old"],rtol=1.e-5,atol=1.e-11)
    table=pd.concat((current,prior.query("arm!=@BASE")),ignore_index=True)
    path=R/f"{tag}_windows.csv.gz"
    table.to_csv(path,index=False)
    comparison=paired(table,PAIRS,(*METRICS,"low_mse","low_lag1")) if is_foil else summarize(table,PAIRS)
    comparison.to_csv(R/f"{tag}_paired.csv",index=False)
    (R/f"{tag}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)),backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),frames=FRAMES,
             comparison=receipt,output=sha(path),scoring_calls=calls,**metadata),indent=2)+"\n")
    print(comparison.query('metric=="mse"').round(5).to_string(index=False))


def source_fit():
    native,prior=Native(),load_condition(BASE)
    registry=json.loads((R/f"{RIDGE}_verification.json").read_text())
    datasets,calls={},{}
    for cohort,(dataset,n) in roles().items():
        cases=origins(dataset,n)
        assert [[r["file"],r["start"]] for r in cases]==registry["starts"][cohort]
        data,calls[cohort]=collect(native,prior,dataset,cases)
        datasets[cohort]=cases,data
        print(cohort,len(cases),calls[cohort],flush=True)
    estimates=train(datasets["fit"],datasets["source_selection"])
    del datasets["fit"]
    rows=[]
    for cohort,(cases,data) in datasets.items():
        for j,batch in enumerate(groups(cases,BATCH)):
            i=slice(j*BATCH,j*BATCH+len(batch))
            append_scores(rows,prior,{k:v[i].cuda() for k,v in data.items()},estimates,cohort,batch)
    finalize(rows,sum(calls[r] for r in datasets),dict(exposure=calls,parameters=WIDTH*MODES,
        models={arm:sha(checkpoint(arm,0,TAG)) for arm in ARMS}),False)


def specification():
    trained=R/f"{TAG}_verification.json"
    receipt=json.loads(trained.read_text())
    for arm,value in receipt["models"].items():
        assert value==sha(checkpoint(arm,0,TAG))
    return dict(backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),code=sha(Path(__file__)),frames=FRAMES,
                fitting=sha(trained),models=receipt["models"],inputs={p.name:sha(p) for p in (PREVIOUS,PROSPECTIVE,SHIFTED)})


def transfer():
    assert json.loads(LOCK.read_text())==specification()
    native,prior=Native(),load_condition(BASE)
    nets={arm:torch.load(checkpoint(arm,0,TAG),map_location="cuda")["weight"] for arm in ARMS}
    first=json.loads((R/f"{FIRST}_verification.json").read_text())["input_digests"]
    interior=json.loads((R/f"{ORIGINS}_verification.json").read_text())["inputs"]
    known={(name,0):v for name,v in first.items()}
    known.update({(r["file"],r["origin"]):{k:r[k] for k in ("prefix","future")} for r in interior})
    rows,calls=[],0
    for case in registered_cases():
        sequence=part(case,case["start"],2*FRAMES)
        assert dict(prefix=digest(sequence[:,:,:FRAMES]),future=digest(sequence[:,:,FRAMES:]))==known[(case["file"],case["start"])]
        data,n=batch_features(native,prior,sequence)
        calls+=n
        append_scores(rows,prior,data,nets,case["dataset"],[case])
    finalize(rows,calls,dict(registration=sha(LOCK)),True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("fit","freeze","score"))
    args=p.parse_args()
    if args.task=="fit":
        source_fit()
    elif args.task=="freeze":
        with LOCK.open("x") as handle:
            json.dump(specification(),handle,indent=2)
            handle.write("\n")
        print("registration",sha(LOCK),flush=True)
    else:
        transfer()
