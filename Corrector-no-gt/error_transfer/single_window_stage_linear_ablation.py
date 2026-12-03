"""Measure how each group of aligned decoder features affects the released forecast."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .foil_archive import part
from .single_window_frozen_observer import state_scores
from .single_window_lead_transfer import METRICS
from .single_window_patch_transport import MODES
from .single_window_residual import FRAMES, measures
from .single_window_ridge_transfer import TAG as FIRST, digest
from .single_window_split_origins import TAG as ORIGINS
from .single_window_stage_linear_release import LinearStageRelease
from .single_window_stage_linear_transfer import TAG as TRANSFER
from .single_window_stage_observer import trajectory_features
from .single_window_supervised_state_transfer import paired
from .single_window_transport_transfer import registered_cases
from .train_signed_field import R

TAG="single_window_stage_linear_ablation"
MAIN="linear_decoder"
BASE="flow_current"
DROPPED={"without_early_slots":(0,1,2,3), "without_early_contrast":(1,3),
         "without_final_contrast":(5,), "without_any_contrast":(1,3,5)}
PAIRS=tuple((MAIN,arm) for arm in (*DROPPED,BASE))


@torch.inference_mode()
def run():
    archive=R/f"{TRANSFER}_windows.csv.gz"
    verified=R/f"{TRANSFER}_verification.json"
    assert sha(archive)==json.loads(verified.read_text())["output"]
    reference=pd.read_csv(archive).query("arm == @MAIN")
    first=json.loads((R/f"{FIRST}_verification.json").read_text())["input_digests"]
    interior=json.loads((R/f"{ORIGINS}_verification.json").read_text())["inputs"]
    known={(file,0):values for file,values in first.items()}
    known.update({(r["file"],r["origin"]):{k:r[k] for k in ("prefix","future")} for r in interior})
    native,readout=Native(),LinearStageRelease()
    rows,calls=[],0
    for case in registered_cases():
        file,origin=case["file"],case["start"]
        data=part(case,origin,2*FRAMES)
        h,y=data[:,:,:FRAMES].contiguous(),data[:,:,FRAMES:]
        assert dict(prefix=digest(h),future=digest(y))==known[(file,origin)]
        b,prior,features,used=trajectory_features(native,readout.prior,h)
        assert used==4
        calls+=used
        base=b+prior
        common,slots=features["common"],features["decoder"]
        forecasts={BASE:base,MAIN:base+readout.apply(common,slots)}
        for arm,drop in DROPPED.items():
            filtered=slots.clone()
            for idx in drop:
                filtered[...,idx*MODES:(idx+1)*MODES]=0.
            forecasts[arm]=base+readout.apply(common,filtered)
        for arm,prediction in forecasts.items():
            stats={k:v.item() for k,v in measures(prediction,y).items()}
            if arm==MAIN:
                previous=reference[(reference.file==file)&(reference.origin==origin)]
                assert len(previous)==1
                np.testing.assert_allclose(previous[list(METRICS)],[[stats[k] for k in METRICS]],rtol=1.e-6,atol=1.e-11)
            low=state_scores(prediction,y,readout.prior.low)
            rows.append(dict(dataset=case["dataset"],condition=case["re"],file=file,origin=origin,arm=arm,
                             seed=0,**stats,**{k:v.item() for k,v in low.items()}))
    table=pd.DataFrame(rows)
    path=R/f"{TAG}_windows.csv.gz"
    table.to_csv(path,index=False)
    report=paired(table,PAIRS,(*METRICS,"low_mse","low_lag1"))
    report.to_csv(R/f"{TAG}_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)),protocol=sha(PROTOCOL),backbone=sha(CHECKPOINT),frames=FRAMES,
             source_replay=sha(verified),output=sha(path),denoiser_calls=calls,masked_slots=DROPPED,
             scope="Same-weight feature interventions after source fit; existing foil files only."),indent=2)+"\n")
    print(report.query('metric in ["mse","low_mse","lag4"]').round(5).to_string(index=False))


if __name__=="__main__":
    run()
