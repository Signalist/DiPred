"""Score source-selected endpoint refits and scale controls on the registered foil origins."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .foil_archive import part
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import TAG as PRIOR, load_condition
from .single_window_endpoint import BASE, CONTROLS, MASK, ORTHOGONAL, PAIRS, PARALLEL, REFITS, TAG as FIT
from .single_window_endpoint import center, endpoint_features, mask_diagnostics, predictions
from .single_window_frozen_observer import state_scores
from .single_window_lead_transfer import METRICS
from .single_window_residual import FRAMES, checkpoint, measures
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, TAG as FIRST, digest
from .single_window_split_origins import LOCK as SHIFTED, TAG as ORIGINS
from .single_window_stage_linear import TAG as LINEAR
from .single_window_stage_linear_ablation import TAG as ABLATION
from .single_window_stage_linear_transfer import TAG as REPLAY
from .single_window_stage_observer import project, trajectory_features
from .single_window_supervised_state_transfer import paired
from .single_window_transport_transfer import registered_cases
from .train_signed_field import R

TAG = "single_window_endpoint_transfer"
LOCK = R / f"{TAG}_registration.json"
PAIRS = (*PAIRS, ("endpoint_hidden","no_corrector"))


def specification():
    source=R/f"{FIT}_verification.json"
    fit=json.loads(source.read_text())
    assert fit["prior"]==sha(checkpoint(BASE,0,PRIOR))
    assert fit["original"]==sha(checkpoint("linear_decoder",0,LINEAR))
    for arm,digest in fit["refits"].items():
        assert sha(checkpoint(arm,0,FIT))==digest
    refs={}
    for tag in (REPLAY,ABLATION):
        receipt=R/f"{tag}_verification.json"
        assert json.loads(receipt.read_text())["output"]==sha(R/f"{tag}_windows.csv.gz")
        refs[tag]=sha(receipt)
    return dict(backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),code=sha(Path(__file__)),frames=FRAMES,
                fitting=sha(source),prior=fit["prior"],scalars=fit["scalars"],refits=fit["refits"],references=refs,
                panels={p.name:sha(p) for p in (PREVIOUS,PROSPECTIVE,SHIFTED)})


@torch.inference_mode()
def score():
    registration=json.loads(LOCK.read_text())
    assert registration==specification()
    native,prior=Native(),load_condition(BASE)
    original=torch.load(checkpoint("linear_decoder",0,LINEAR),map_location="cuda")["weight"]
    fitted={arm:torch.load(checkpoint(arm,0,FIT),map_location="cuda")["weight"] for arm in REFITS}
    refs=pd.read_csv(R/f"{REPLAY}_windows.csv.gz").query('arm in ["simple","capacity_simple"]')
    archived=pd.read_csv(R/f"{ABLATION}_windows.csv.gz").query('arm in ["without_early_slots","flow_current","linear_decoder"]')
    first=json.loads((R/f"{FIRST}_verification.json").read_text())["input_digests"]
    later=json.loads((R/f"{ORIGINS}_verification.json").read_text())["inputs"]
    inputs={(file,0):value for file,value in first.items()}
    inputs.update({(r["file"],r["origin"]):{k:r[k] for k in ("prefix","future")} for r in later})
    rows,low,diagnostics,calls=[],[],[],0
    for case in registered_cases():
        origin,file=case["start"],case["file"]
        data=part(case,origin,2*FRAMES)
        h,y=data[:,:,:FRAMES].contiguous(),data[:,:,FRAMES:]
        assert dict(prefix=digest(h),future=digest(y))==inputs[(file,origin)]
        raw,c,features,used=trajectory_features(native,prior,h,verify=not rows)
        assert used==4
        calls+=used
        base=raw+c
        signals=dict(**endpoint_features(features), base=base, raw=raw,
                     raw_damping=center(project(raw/UNIT,prior.low)),fixed_damping=center(project(base/UNIT,prior.low)),
                     x=center(torch.cat((features["common"],features["decoder"]),dim=-1)))
        outputs=predictions(prior,signals,original,fitted,registration["scalars"])
        key=dict(dataset=case["dataset"],file=file,condition=case["re"],origin=origin,seed=0)
        diagnostics.append(dict(**key,**{k:v.item() for k,v in mask_diagnostics(signals,original).items()}))
        for arm,forecast in outputs.items():
            scores={k:v.item() for k,v in measures(forecast,y).items()}
            if arm in (MASK,BASE,"linear_decoder"):
                label="without_early_slots" if arm==MASK else arm
                old=archived[(archived.file==file)&(archived.origin==origin)&(archived.arm==label)]
                assert len(old)==1
                np.testing.assert_allclose(old[list(METRICS)],[[scores[k] for k in METRICS]],
                                           rtol=1.e-5,atol=1.e-10)
            meta=dict(**key,arm=arm)
            rows.append(dict(**meta,**scores))
            low.append(dict(**meta,**{k:v.item() for k,v in state_scores(forecast,y,prior.low).items()}))
    current=pd.DataFrame(rows)
    table=pd.concat((current,refs),ignore_index=True)
    rank,geometry=pd.DataFrame(low),pd.DataFrame(diagnostics)
    path,low_path,diag_path=(R/f"{TAG}_{kind}.csv.gz" for kind in ("windows","low_windows","mask_diagnostics"))
    table.to_csv(path,index=False)
    rank.to_csv(low_path,index=False)
    geometry.to_csv(diag_path,index=False)
    report=paired(table,PAIRS,METRICS)
    report.to_csv(R/f"{TAG}_paired.csv",index=False)
    paired(rank,tuple((a,b) for a,b in PAIRS if b not in ("simple","capacity_simple")),
           ("low_mse","low_lag1")).to_csv(R/f"{TAG}_low_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(registration=sha(LOCK),output=sha(path),low_output=sha(low_path),diagnostics=sha(diag_path),
             denoiser_calls=calls,forecasts=current[["file","origin"]].drop_duplicates().shape[0]),
        indent=2)+"\n")
    print(report.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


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
