"""Replay the frozen history observer at the registered 20-to-20 foil origins."""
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
from .single_window_condition_transport import TAG as PRIOR
from .single_window_frozen_observer import ARMS, BASE, EDITORS, PAIRS, PRIMARY, REFERENCE, TAG as FIT, WIDE
from .single_window_frozen_observer import load_observer, predictions, state_scores
from .single_window_lead_transfer import METRICS
from .single_window_patch_transport import MODES, PATCHES
from .single_window_residual import FRAMES, checkpoint, measures
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, TAG as FIRST, digest
from .single_window_split_origins import LOCK as SHIFTED, TAG as ORIGINS
from .single_window_supervised_state_transfer import TAG as REPLAY, paired
from .single_window_transport_transfer import registered_cases
from .train_signed_field import R

TAG="single_window_frozen_observer_transfer"
LOCK=R/f"{TAG}_registration.json"
REFERENCE_DATA=R/f"{REPLAY}_windows.csv.gz"
RECEIPT=R/f"{REPLAY}_verification.json"


def specification():
    fitted=R/f"{FIT}_verification.json"
    training=json.loads(fitted.read_text())
    for seed,arms in training["models"].items():
        for arm,digest in arms.items():
            assert digest==sha(checkpoint(arm,int(seed),FIT))
    assert sha(REFERENCE_DATA)==json.loads(RECEIPT.read_text())["output"]
    assert sha(checkpoint(BASE,0,PRIOR))==training["baseline"]
    return dict(code=sha(Path(__file__)),backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),frames=FRAMES,
                fitted=sha(fitted),baseline=training["baseline"],models=training["models"],reference=sha(RECEIPT),
                panels={p.name:sha(p) for p in (PREVIOUS,PROSPECTIVE,SHIFTED)})


@torch.inference_mode()
def transport_check(models):
    output=[]
    for seed, nets in models.items():
        net=nets[PRIMARY]
        driver=torch.zeros((1,FRAMES,MODES,PATCHES),device=net.transition.device)
        origin,cell=5,4*16+8
        driver[:,origin,:,cell]=1.
        recurrence=net.evolve(driver,"previous")
        same_frame=net.evolve(driver,"current")
        assert recurrence[:,:origin].count_nonzero()==0
        assert same_frame[:,origin+1:].count_nonzero()==0
        following=recurrence[:,origin+1].square()
        outside=torch.cat((following[...,:cell],following[...,cell+1:]),dim=-1).sum().item()
        output.append(dict(seed=seed,inject_at=origin+1,observe_at=origin+2,off_patch_energy=outside,
                           same_patch_energy=following[...,cell].sum().item()))
    return output


@torch.inference_mode()
def score():
    frozen=json.loads(LOCK.read_text())
    assert frozen==specification()
    native=Native()
    models={int(seed):{arm:load_observer(arm,int(seed)) for arm in ARMS} for seed in frozen["models"]}
    reference_arms=(*REFERENCE,WIDE)
    prior=pd.read_csv(REFERENCE_DATA).query("arm in @reference_arms")
    first=json.loads((R/f"{FIRST}_verification.json").read_text())["input_digests"]
    inner=json.loads((R/f"{ORIGINS}_verification.json").read_text())["inputs"]
    inputs={(file,0):value for file,value in first.items()}
    inputs.update({(r["file"],r["origin"]):{k:r[k] for k in ("prefix","future")} for r in inner})
    rows,low,calls=[],[],0
    for case in registered_cases():
        file,origin=case["file"],case["start"]
        values=part(case,origin,2*FRAMES)
        h,y=values[:,:,:FRAMES].contiguous(),values[:,:,FRAMES:]
        assert dict(prefix=digest(h),future=digest(y))==inputs[(file,origin)]
        with Trajectory(native) as trace:
            b,_=trace.issue(Reference(None),None,h,0)
        assert trace.calls==4
        calls+=trace.calls
        keys=dict(dataset=case["dataset"],file=file,condition=case["re"],origin=origin)
        reference=prior[(prior.file==file)&(prior.origin==origin)&(prior.arm==BASE)]
        assert len(reference)==1
        for seed,nets in models.items():
            issued=predictions(nets,native,h,b)
            basis=nets[PRIMARY].prior.low
            fixed_scores=measures(issued[BASE],y)
            np.testing.assert_allclose(reference[list(METRICS)],[[fixed_scores[k].item() for k in METRICS]],
                                       rtol=1.e-6,atol=1.e-11)
            for arm,output in issued.items():
                meta=dict(**keys,seed=seed,arm=arm)
                low.append(dict(**meta,**{k:v.item() for k,v in state_scores(output,y,basis).items()}))
                if arm!=BASE:
                    rows.append(dict(**meta,**{k:v.item() for k,v in measures(output,y).items()}))
    current,rank=pd.DataFrame(rows),pd.DataFrame(low)
    table=pd.concat((prior,current),ignore_index=True)
    path,low_path=(R/f"{TAG}_{name}.csv.gz" for name in ("windows","low_windows"))
    table.to_csv(path,index=False)
    rank.to_csv(low_path,index=False)
    summary=paired(table,PAIRS,METRICS)
    summary.to_csv(R/f"{TAG}_paired.csv",index=False)
    state_pairs=tuple((a,b) for a,b in PAIRS if b in (*ARMS,*EDITORS,BASE))
    paired(rank,state_pairs,("low_mse","low_lag1")).to_csv(R/f"{TAG}_low_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(registration=sha(LOCK),output=sha(path),low_output=sha(low_path),denoiser_calls=calls,
             forecasts=current[["file","origin"]].drop_duplicates().shape[0],pulse=transport_check(models)),indent=2)+"\n")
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
