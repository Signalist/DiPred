"""Validate source-selected direction gates and their scores on a shared carrier."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .foil_archive import part
from .single_window_condition_transport import load_condition
from .single_window_direction_gate import ARMS, BASE, CONTROLS, MAIN, PAIRS, TAG as FIT
from .single_window_direction_gate import evaluate, load_gate, observations, release
from .single_window_endpoint_transfer import TAG as ENDPOINT
from .single_window_lead_transfer import METRICS
from .single_window_residual import FRAMES, checkpoint
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, TAG as FIRST, digest
from .single_window_split_origins import LOCK as SHIFTED, TAG as ORIGINS
from .single_window_stage_shape import TAG as SHAPE
from .single_window_supervised_state_transfer import paired
from .single_window_transport_transfer import registered_cases
from .train_signed_field import R

TAG = "single_window_direction_gate_transfer"
LOCK = R/f"{TAG}_registration.json"


def specification():
    trained=R/f"{FIT}_verification.json"
    complete=json.loads(trained.read_text())
    assert complete["proposal"]==sha(checkpoint("shape_decoder",0,SHAPE))
    for seed,arms in complete["weights"].items():
        for a,digest in arms.items():
            assert sha(checkpoint(a,int(seed),FIT))==digest
    confidence=R/f"{FIT}_confidence.csv.gz"
    assert sha(confidence)==complete["output"]["confidence"]
    tables={}
    for tag in (ENDPOINT,f"{SHAPE}_transfer"):
        receipt=R/f"{tag}_verification.json"
        assert json.loads(receipt.read_text())["output"]==sha(R/f"{tag}_windows.csv.gz")
        tables[tag]=sha(receipt)
    return dict(backbone=sha(CHECKPOINT),code=sha(Path(__file__)),protocol=sha(PROTOCOL),frames=FRAMES,
                training=sha(trained),weights=complete["weights"],proposal=complete["proposal"],references=tables,
                cases={p.name:sha(p) for p in (PREVIOUS,PROSPECTIVE,SHIFTED)})


def source_rates():
    try:
        table=pd.read_csv(R/f"{FIT}_confidence.csv.gz")
    except pd.errors.EmptyDataError:
        return {}
    available=table.query('arm==@MAIN and dataset=="source_selection"').groupby("seed")[["support","sum_positive"]].sum()
    return (available.sum_positive/available.support).to_dict()


@torch.inference_mode()
def common_calibration(nets,data,key,source_prior):
    main=nets[MAIN]
    proposal,first,last=(data[k] for k in ("proposal","early","late"))
    _,carry,_=main(proposal,first,last)
    _,_,label,active=evaluate(main,data)
    if not active.any():
        return []
    prediction={}
    for arm in (MAIN,"lead_gate_recurrent","norm_gate_recurrent"):
        net=nets[arm]
        kind,_=ARMS[arm]
        scores=[torch.zeros_like(carry[:,0,:,0])]
        for t in range(1,FRAMES):
            scores.append(net.gate(proposal[:,t],carry[:,t],first[:,t],last[:,t],t,kind))
        prediction[arm]=torch.stack(scores,dim=1).sigmoid()[active]
    target=label[active]
    prediction.update(constant_half=torch.full_like(target,.5),
                      constant_source=torch.full_like(target,float(source_prior)))
    rows=[]
    for arm,p in prediction.items():
        bins=(5*p).floor().long().clamp_max(4)
        for b in range(5):
            selected=bins==b
            if selected.any():
                x,y=p[selected],target[selected]
                rows.append(dict(**key,arm=arm,bucket=b,support=len(x),sum_prediction=x.sum().item(),
                                 sum_positive=y.sum().item(),brier_sum=(x-y).square().sum().item()))
    return rows


def summarize_common(rows):
    base = pd.DataFrame(rows)
    if base.empty:
        return pd.DataFrame()
    keys = ["dataset","condition","file","origin","seed","arm"]
    totals = base.groupby(keys)[["support","sum_prediction","sum_positive","brier_sum"]].sum().reset_index()
    totals["brier"] = totals.brier_sum/totals.support
    pairs = tuple((MAIN,arm) for arm in ("lead_gate_recurrent","norm_gate_recurrent",
                                        "constant_half","constant_source"))
    return paired(totals,pairs,("brier",))


@torch.inference_mode()
def score():
    locked=json.loads(LOCK.read_text())
    assert locked==specification()
    native,prior=Native(),load_condition(BASE)
    weight=torch.load(checkpoint("shape_decoder",0,SHAPE),map_location="cuda")["weight"]
    models={int(s):{arm:load_gate(arm,int(s)) for arm in ARMS} for s in locked["weights"]}
    seeds=source_rates()
    refs=pd.read_csv(R/f"{ENDPOINT}_windows.csv.gz").query('arm in ["linear_decoder","capacity_simple","simple"]')
    old=pd.read_csv(R/f"{SHAPE}_transfer_windows.csv.gz").query('arm=="shape_decoder" or arm==@BASE')
    first=json.loads((R/f"{FIRST}_verification.json").read_text())["input_digests"]
    shifted=json.loads((R/f"{ORIGINS}_verification.json").read_text())["inputs"]
    known={(file,0):v for file,v in first.items()}
    known.update({(r["file"],r["origin"]):{k:r[k] for k in ("prefix","future")} for r in shifted})
    rows,risk,common,calls=[],[],[],0
    for case in registered_cases():
        file,origin=case["file"],case["start"]
        raw=part(case,origin,2*FRAMES)
        assert dict(prefix=digest(raw[:,:,:FRAMES]),future=digest(raw[:,:,FRAMES:]))==known[(file,origin)]
        data,n=observations(native,prior,weight,raw)
        assert n==4
        calls+=n
        for seed,nets in models.items():
            record=dict(dataset=case["dataset"],file=file,origin=origin,condition=case["re"],seed=seed)
            release(prior,nets,data,[record],rows,risk)
            common.extend(common_calibration(nets,data,record,seeds.get(seed,.5)))
    direct=pd.DataFrame(rows)
    keys=["dataset","file","origin","arm"]
    anchors=direct.query('arm=="shape_decoder" or arm==@BASE').groupby(keys).mse.mean()
    check=old.set_index(keys).mse
    np.testing.assert_allclose(anchors.sort_index(),check.sort_index(),rtol=1.e-5,atol=1.e-11)
    table=pd.concat((direct,refs),ignore_index=True)
    paths={label:R/f"{TAG}_{label}.csv.gz" for label in ("windows","confidence","common_confidence")}
    table.to_csv(paths["windows"],index=False)
    bins=("dataset","file","origin","condition","seed","arm","bucket","support",
          "sum_prediction","sum_positive","brier_sum")
    pd.DataFrame(risk,columns=bins).to_csv(paths["confidence"],index=False)
    pd.DataFrame(common,columns=bins).to_csv(paths["common_confidence"],index=False)
    summarize_common(common).to_csv(R/f"{TAG}_common_brier_paired.csv",index=False)
    report=paired(table,PAIRS,METRICS)
    report.to_csv(R/f"{TAG}_paired.csv",index=False)
    paired(direct,tuple((a,b) for a,b in PAIRS if b not in ("linear_decoder","simple","capacity_simple")),
           ("low_mse","low_lag1")).to_csv(R/f"{TAG}_low_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(registration=sha(LOCK),output={k:sha(p) for k,p in paths.items()},denoiser_calls=calls,
             forecasts=direct[["file","origin"]].drop_duplicates().shape[0],source_positive_fraction=seeds),indent=2)+"\n")
    print(report.query('metric == "mse"').round(5).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("freeze","score"))
    args=parser.parse_args()
    if args.task=="freeze":
        with LOCK.open("x") as fd:
            json.dump(specification(),fd,indent=2)
            fd.write("\n")
        print("registration",sha(LOCK),flush=True)
    else:
        score()
