"""Replay the aligned stage readouts using the registered 20-frame input origins."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .foil_archive import part
from .single_window_condition_transport import TAG as PRIOR, load_condition
from .single_window_frozen_observer import state_scores
from .single_window_frozen_observer_transfer import TAG as HISTORY
from .single_window_lead_transfer import METRICS
from .single_window_patch_transport import MODES, PATCHES
from .single_window_residual import FRAMES, checkpoint, measures
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, TAG as FIRST, digest
from .single_window_split_origins import LOCK as SHIFTED, TAG as ORIGINS
from .single_window_stage_observer import ARMS, BASE, EDITS, PAIRS, REFERENCES, TAG as FIT
from .single_window_stage_observer import load_stage, predictions, trajectory_features
from .single_window_supervised_state_transfer import paired
from .single_window_transport_transfer import registered_cases
from .train_signed_field import R

TAG="single_window_stage_observer_transfer"
LOCK=R/f"{TAG}_registration.json"
REFERENCE=R/f"{HISTORY}_windows.csv.gz"
RECEIPT=R/f"{HISTORY}_verification.json"


def specification():
    source=R/f"{FIT}_verification.json"
    fitted=json.loads(source.read_text())
    assert fitted["prior"]==sha(checkpoint(BASE,0,PRIOR))
    for seed,arms in fitted["weights"].items():
        for arm,digest in arms.items():
            assert digest==sha(checkpoint(arm,int(seed),FIT))
    assert sha(REFERENCE)==json.loads(RECEIPT.read_text())["output"]
    return dict(code=sha(Path(__file__)),backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),frames=FRAMES,
                source=sha(source),weights=fitted["weights"],prior=fitted["prior"],comparison=sha(RECEIPT),
                panels={p.name:sha(p) for p in (PREVIOUS,PROSPECTIVE,SHIFTED)})


@torch.inference_mode()
def impulse(models):
    rows=[]
    for seed,nets in models.items():
        net=nets["decoder_recurrent"]
        proposal=torch.zeros(1,FRAMES,MODES,PATCHES,device=net.transition.device)
        injected,patch=5,4*16+8
        proposal[:,injected,:,patch]=1.
        state=net.state(proposal,True)
        local=net.state(proposal,False)
        assert state[:,:injected].count_nonzero()==0
        assert local[:,injected+1:].count_nonzero()==0
        effect=state[:,injected+1].square()
        off=effect[...,:patch].sum()+effect[...,patch+1:].sum()
        rows.append(dict(seed=seed,from_frame=injected+1,to_frame=injected+2,off_patch_energy=off.item()))
    return rows


@torch.inference_mode()
def score():
    locked=json.loads(LOCK.read_text())
    assert locked==specification()
    native,prior=Native(),load_condition(BASE)
    models={int(seed):{arm:load_stage(arm,int(seed)) for arm in ARMS} for seed in locked["weights"]}
    earlier=pd.read_csv(REFERENCE).query("arm in @REFERENCES")
    first=json.loads((R/f"{FIRST}_verification.json").read_text())["input_digests"]
    interior=json.loads((R/f"{ORIGINS}_verification.json").read_text())["inputs"]
    measured={(file,0):value for file,value in first.items()}
    measured.update({(r["file"],r["origin"]):{k:r[k] for k in ("prefix","future")} for r in interior})
    rows,low,calls=[],[],0
    for case in registered_cases():
        origin,file=case["start"],case["file"]
        data=part(case,origin,2*FRAMES)
        h,y=data[:,:,:FRAMES].contiguous(),data[:,:,FRAMES:]
        assert dict(prefix=digest(h),future=digest(y))==measured[(file,origin)]
        b,c,features,used=trajectory_features(native,prior,h,verify=not rows)
        assert used==4
        calls+=used
        fixed=b+c
        old=earlier[(earlier.file==file)&(earlier.origin==origin)&(earlier.arm==BASE)]
        expected=measures(fixed,y)
        assert len(old)==1
        np.testing.assert_allclose(old[list(METRICS)],[[expected[m].item() for m in METRICS]],rtol=1.e-6,atol=1.e-11)
        key=dict(dataset=case["dataset"],file=file,condition=case["re"],origin=origin)
        for seed,nets in models.items():
            for arm,value in predictions(nets,fixed,features).items():
                metadata=dict(**key,seed=seed,arm=arm)
                low.append(dict(**metadata,**{k:v.item() for k,v in state_scores(value,y,prior.low).items()}))
                if arm!=BASE:
                    rows.append(dict(**metadata,**{k:v.item() for k,v in measures(value,y).items()}))
    new,states=pd.DataFrame(rows),pd.DataFrame(low)
    table=pd.concat((earlier,new),ignore_index=True)
    path,low_path=(R/f"{TAG}_{tail}.csv.gz" for tail in ("windows","low_windows"))
    table.to_csv(path,index=False)
    states.to_csv(low_path,index=False)
    report=paired(table,PAIRS,METRICS)
    report.to_csv(R/f"{TAG}_paired.csv",index=False)
    latent_pairs=tuple((a,b) for a,b in PAIRS if b in (*ARMS,*EDITS,BASE))
    paired(states,latent_pairs,("low_mse","low_lag1")).to_csv(R/f"{TAG}_low_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(registration=sha(LOCK),output=sha(path),low_output=sha(low_path),denoiser_calls=calls,
             forecasts=new[["file","origin"]].drop_duplicates().shape[0],pulse=impulse(models)),indent=2)+"\n")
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
