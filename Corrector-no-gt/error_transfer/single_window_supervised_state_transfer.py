"""Replay supervised state models on the registered 20-to-20 foil forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .foil_archive import part
from .local_pulse_credit import Trajectory
from .reflected_residual_training import Reference
from .score_native_feedback_loss import estimate
from .score_patch_coefficients import as_matrix
from .single_window_condition_transfer import TAG as CONDITION
from .single_window_condition_transport import load_condition
from .single_window_lead_transfer import METRICS
from .single_window_residual import FRAMES, checkpoint, load_one, measures, predict_cached
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, TAG as FIRST, digest
from .single_window_split_origins import LOCK as SHIFTED, TAG as ORIGINS
from .single_window_supervised_state import ARMS, EDITS, PAIRS, PRIMARY, REFERENCES, TAG as TRAIN, WIDE
from .single_window_supervised_state import MatchingSimple, forecasts, load_state
from .single_window_transport_tangent import TAG as FIXED
from .single_window_transport_transfer import load_model, registered_cases
from .train_signed_field import R

TAG = "single_window_supervised_state_transfer"
LOCK = R/f"{TAG}_registration.json"
BASELINE = R/f"{CONDITION}_windows.csv.gz"
RECEIPT = R/f"{CONDITION}_verification.json"
PAIRS = (*PAIRS, (PRIMARY,"flow_current"), ("state_direct","flow_current"))
LOW_PAIRS = tuple((PRIMARY,a) for a in (*[arm for arm in ARMS if arm != PRIMARY],*EDITS,WIDE,
                                       "frame_spatial","flow_current"))
LOW_PAIRS += (("state_direct","direct_mse"),("state_direct","flow_current"))


def specification():
    fitted=R/f"{TRAIN}_verification.json"
    weights=json.loads(fitted.read_text())["weights"]
    for seed,models in weights.items():
        for arm,value in models.items():
            assert value == sha(checkpoint(arm,int(seed),TRAIN))
    assert sha(BASELINE)==json.loads(RECEIPT.read_text())["output"]
    return dict(backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),code=sha(Path(__file__)),frames=FRAMES,
                fitted=sha(fitted),models=weights,reference=sha(RECEIPT),
                cases={p.name:sha(p) for p in (PREVIOUS,PROSPECTIVE,SHIFTED)})


def paired(table,pairs,metrics):
    records=[]
    for cohort,panel in table.groupby("dataset"):
        files=panel.groupby(["condition","file","arm"])[list(metrics)].mean().unstack()
        groups=files.groupby(level=0).mean()
        groups.index=pd.MultiIndex.from_arrays((groups.index,["Re"]*len(groups)),names=["condition","file"])
        for metric in metrics:
            values=groups[metric]
            for arm,control in pairs:
                stats=estimate((-values).assign(field_energy=values[control]),arm,control,True)
                records.append(dict(dataset=cohort,metric=metric,arm=arm,control=control,files=len(files),
                                    groups=stats.pop("files"),**stats))
    return pd.DataFrame(records)


@torch.inference_mode()
def score():
    receipt=json.loads(LOCK.read_text())
    assert receipt==specification()
    native=Native()
    seeds=tuple(int(seed) for seed in receipt["models"])
    fitted={s:{arm:load_state(arm,s) for arm in ARMS} for s in seeds}
    simple={s:load_one(WIDE,s,tag=TRAIN,factory=lambda _:MatchingSimple()) for s in seeds}
    fixed=load_model("frame_spatial",0,FIXED)
    current=load_condition("flow_current")
    original=json.loads((R/f"{FIRST}_verification.json").read_text())["input_digests"]
    shifted=json.loads((R/f"{ORIGINS}_verification.json").read_text())["inputs"]
    known={(file,0):value for file,value in original.items()}
    known.update({(r["file"],r["origin"]):{k:r[k] for k in ("prefix","future")} for r in shifted})
    reference = (*REFERENCES,"flow_current")
    previous=pd.read_csv(BASELINE).query("arm in @reference")
    rows,low,calls=[],[],0
    for case in registered_cases():
        origin,file=case["start"],case["file"]
        part40=part(case,origin,2*FRAMES)
        h,y=part40[:,:,:FRAMES].contiguous(),part40[:,:,FRAMES:]
        assert dict(prefix=digest(h),future=digest(y))==known[(file,origin)]
        with Trajectory(native) as trace:
            b,_=trace.issue(Reference(None),None,h,0)
        assert trace.calls==4
        calls+=trace.calls
        key=dict(dataset=case["dataset"],file=file,origin=origin,condition=case["re"])
        for arm,prediction in (("frame_spatial",b+fixed.correction(native,h,b)),
                               ("flow_current",b+current.correction(native,h,b))):
            old=previous[(previous.file==file)&(previous.origin==origin)&(previous.arm==arm)]
            assert len(old)==1
            replay=measures(prediction,y)
            np.testing.assert_allclose(old[list(METRICS)],[[replay[m].item() for m in METRICS]],rtol=1.e-6,atol=1.e-11)
            aux=as_matrix(prediction-y).transpose(2,3) @ fixed.low
            time=aux-aux.mean(dim=1,keepdim=True)
            low.append(dict(**key,seed=0,arm=arm,low_mse=time.square().mean().item(),
                            low_lag1=time.diff(dim=1).square().mean().item()))
        for seed,models in fitted.items():
            variants=forecasts(models,native,h,b)
            variants[WIDE]=predict_cached(simple[seed],native,h,b)
            for arm,prediction in variants.items():
                values=measures(prediction,y)
                metadata=dict(**key,seed=seed,arm=arm)
                rows.append(dict(**metadata,**{k:v.item() for k,v in values.items()}))
                aux=as_matrix(prediction-y).transpose(2,3) @ fixed.low
                time=aux-aux.mean(dim=1,keepdim=True)
                low.append(dict(**metadata,low_mse=time.square().mean().item(),low_lag1=time.diff(dim=1).square().mean().item()))
    new,low_table=pd.DataFrame(rows),pd.DataFrame(low)
    full=pd.concat((new,previous),ignore_index=True)
    path=R/f"{TAG}_windows.csv.gz"
    low_path=R/f"{TAG}_low_windows.csv.gz"
    full.to_csv(path,index=False)
    low_table.to_csv(low_path,index=False)
    summary=paired(full,PAIRS,METRICS)
    summary.to_csv(R/f"{TAG}_paired.csv",index=False)
    paired(low_table,LOW_PAIRS,("low_mse","low_lag1")).to_csv(R/f"{TAG}_low_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(registration=sha(LOCK),output=sha(path),low_output=sha(low_path),denoiser_calls=calls,
             forecasts=new[["file","origin"]].drop_duplicates().shape[0]),indent=2)+"\n")
    print(summary.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("freeze","score"))
    if parser.parse_args().task=="freeze":
        with LOCK.open("x") as handle:
            json.dump(specification(),handle,indent=2)
            handle.write("\n")
        print("registration",sha(LOCK),flush=True)
    else:
        score()
