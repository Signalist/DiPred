"""Replay the full-source stage regressions without fitting to the foil archive."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .foil_archive import part
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import load_condition
from .single_window_frozen_observer import state_scores
from .single_window_lead_transfer import METRICS
from .single_window_residual import FRAMES, checkpoint, measures
from .single_window_ridge_state import reconstruction
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, TAG as FIRST, digest
from .single_window_split_origins import LOCK as SHIFTED, TAG as ORIGINS
from .single_window_stage_linear import ARMS, BASE, PAIRS, REFERENCES, TAG as FIT
from .single_window_stage_observer import trajectory_features
from .single_window_stage_observer_transfer import TAG as NEURAL
from .single_window_supervised_state_transfer import paired
from .single_window_transport_transfer import registered_cases
from .train_signed_field import R

TAG="single_window_stage_linear_transfer"
LOCK=R/f"{TAG}_registration.json"
REFERENCE=R/f"{NEURAL}_windows.csv.gz"
RECEIPT=R/f"{NEURAL}_verification.json"


def specification():
    trained=R/f"{FIT}_verification.json"
    fitted=json.loads(trained.read_text())
    for arm,value in fitted["weights"].items():
        assert value==sha(checkpoint(arm,0,FIT))
    assert sha(REFERENCE)==json.loads(RECEIPT.read_text())["output"]
    return dict(backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),code=sha(Path(__file__)),frames=FRAMES,
                source=sha(trained),reference=sha(RECEIPT),weights=fitted["weights"],
                inputs={p.name:sha(p) for p in (PREVIOUS,PROSPECTIVE,SHIFTED)})


@torch.inference_mode()
def score():
    assert json.loads(LOCK.read_text())==specification()
    native,prior=Native(),load_condition(BASE)
    nets={a:torch.load(checkpoint(a,0,FIT),map_location="cuda")["weight"] for a in ARMS}
    first=json.loads((R/f"{FIRST}_verification.json").read_text())["input_digests"]
    later=json.loads((R/f"{ORIGINS}_verification.json").read_text())["inputs"]
    inputs={(file,0):values for file,values in first.items()}
    inputs.update({(r["file"],r["origin"]):{k:r[k] for k in ("prefix","future")} for r in later})
    older=pd.read_csv(REFERENCE).query("arm in @REFERENCES")
    records,low,calls=[],[],0
    for case in registered_cases():
        origin,file=case["start"],case["file"]
        data=part(case,origin,2*FRAMES)
        h,y=data[:,:,:FRAMES].contiguous(),data[:,:,FRAMES:]
        assert dict(prefix=digest(h),future=digest(y))==inputs[(file,origin)]
        raw,residual,features,used=trajectory_features(native,prior,h,verify=not records)
        assert used==4
        calls+=used
        base=raw+residual
        ref=older[(older.file==file)&(older.origin==origin)&(older.arm==BASE)]
        actual=measures(base,y)
        assert len(ref)==1
        np.testing.assert_allclose(ref[list(METRICS)],[[actual[k].item() for k in METRICS]],rtol=1.e-6,atol=1.e-11)
        variants={BASE:base}
        for arm,mode in ARMS.items():
            x=torch.cat((features["common"],features[mode]),dim=-1)
            x=x-x.mean(dim=1,keepdim=True)
            variants[arm]=base+UNIT*reconstruction((x@nets[arm])@prior.low.T)
        for arm,forecast in variants.items():
            row=dict(dataset=case["dataset"],condition=case["re"],file=file,origin=origin,arm=arm,seed=0)
            if arm!=BASE:
                records.append(dict(**row,**{k:v.item() for k,v in measures(forecast,y).items()}))
            low.append(dict(**row,**{k:v.item() for k,v in state_scores(forecast,y,prior.low).items()}))
    new,low=pd.DataFrame(records),pd.DataFrame(low)
    current=pd.concat((older,new),ignore_index=True)
    path,low_path=(R/f"{TAG}_{suffix}.csv.gz" for suffix in ("windows","low_windows"))
    current.to_csv(path,index=False)
    low.to_csv(low_path,index=False)
    summary=paired(current,PAIRS,METRICS)
    summary.to_csv(R/f"{TAG}_paired.csv",index=False)
    paired(low,tuple((a,b) for a,b in PAIRS if b in (*ARMS,BASE)),("low_mse","low_lag1")).to_csv(
        R/f"{TAG}_low_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(registration=sha(LOCK),output=sha(path),low_output=sha(low_path),denoiser_calls=calls,
             forecasts=new[["file","origin"]].drop_duplicates().shape[0]),indent=2)+"\n")
    print(summary.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("freeze","score"))
    if parser.parse_args().task=="freeze":
        with LOCK.open("x") as fd:
            json.dump(specification(),fd,indent=2)
            fd.write("\n")
        print("registration",sha(LOCK),flush=True)
    else:
        score()
