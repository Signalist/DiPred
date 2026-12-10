"""Issue a staged forecast from one observed window and one four-step Native run."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from block_data import endpoints
from causal_transport import CausalHead, OUT as REFERENCE
from episode_data import Support
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_phase import trusted
from fit_relative_probe import OUT as RELATIVE
from fit_shear_transfer import OUT as SCHEDULE
from fit_transport_state import transport
from kinematics_data import digest
from prepare_initial_field import ARM as MOTION, FIRST, OUT as INITIAL, model_from
from prepare_members import OUT as CACHE, hash_array, issue
from probe_observability import features, score
from revision_data import ReferenceIssue

from fit_lag_objective import OUT as LAG_FIT
from fit_phase_order import ARMS as PHASE_ARMS, OUT as PHASE_FIT, conditions
from fit_snapshot_order import CONTROL, OUT as SNAPSHOTS, transform

DIRECT = "causal_direct"
DEPLOY = (DIRECT,"ordered_lag1")
AUDIT = (*DEPLOY,*PHASE_ARMS,CONTROL)


@torch.inference_mode()
def pack(rows,fields):
    fixed=SCHEDULE/"42"
    alpha=trusted(RELATIVE,"signed.pt")["source_constant"]
    anchor=json.loads((fixed/"definition.json").read_text())["anchor"]
    ends=endpoints(rows,fields,anchor,fixed)
    source,scale,_=features(rows,fields,ends,alpha,anchor)
    first=model_from(FIRST/"42"/MOTION,source[MOTION].shape[1])
    early=score(first,source[MOTION],scale)
    trusted(INITIAL,"scalar_profile.csv")
    curve=pd.read_csv(INITIAL/"scalar_profile.csv").coefficient.to_numpy()
    return transport(rows,fields,ends,early,alpha,anchor,curve)


def location(arm,seed):
    found = {DIRECT:REFERENCE,"ordered_lag1":LAG_FIT,CONTROL:SNAPSHOTS,
             **{k:PHASE_FIT for k in PHASE_ARMS}}
    point=found[arm]/str(seed)/arm
    trusted(point,"step480.pt")
    return point/"step480.pt"


@torch.inference_mode()
def read(p,seed,arms):
    result={}
    altered={}
    if set(arms).intersection(PHASE_ARMS):
        altered=conditions(p)[0]
    if CONTROL in arms:
        altered[CONTROL]=transform(p)[0]
    base=p.anchor.cpu()
    idx=torch.arange(len(base),device=p.anchor.device)
    for name in arms:
        v=altered.get(name,p)
        file=location(name,seed)
        model=CausalHead(v.features.phase.shared.shape[1]).cuda().eval()
        model.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
        torch.cuda.synchronize()
        start=perf_counter()
        forecast=torch.cat([model(v,g,DIRECT)[0].cpu() for g in idx.split(12)])
        torch.cuda.synchronize()
        assert forecast.shape==base.shape and torch.equal(forecast[:,:,0],base[:,:,0]) and forecast.isfinite().all()
        result[name]=dict(forecast=forecast,seconds_heads=perf_counter()-start,weights=digest(file))
    return result


@torch.inference_mode()
def infer(x,rate,seed,arms):
    if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not len(x) or not x.isfinite().all():
        raise ValueError("Expected finite nonempty physical velocity [N,2,20,32,64].")
    observed=x.float().contiguous().cpu()
    r=pd.DataFrame({"rate":np.full(len(x),rate)})
    net,short=ReferenceIssue(),Support()
    torch.cuda.synchronize()
    start=perf_counter()
    fields,calls=issue(observed,net,short)
    torch.cuda.synchronize()
    after=perf_counter()
    fields["x"]=observed
    p=pack(r,fields)
    torch.cuda.synchronize()
    packed=perf_counter()
    head=read(p,seed,arms)
    assert calls==4*len(x)
    return dict(results=head,native=fields["native"],fixed_initial=p.anchor.cpu(),
                native_denoises=calls,seconds_issue=after-start,seconds_pack=packed-after,rate=rate,seed=seed)


def smoke(path,seed):
    if path.exists():
        raise FileExistsError(path)
    reference=trusted(CACHE,"velocity_bank.pt")
    stored=torch.load(CACHE/"velocity_bank.pt",map_location="cpu",weights_only=True)
    fields={k:v[:1] for k,v in stored.items() if k!="y"}
    x=fields["x"]
    issued=infer(x,1,seed,AUDIT)
    replay=read(pack(pd.DataFrame({"rate":[1]}),fields),seed,AUDIT)
    record={k:v for k,v in issued.items() if not torch.is_tensor(v) and k!="results"}
    record["results"]={}
    for arm,v in issued["results"].items():
        err=(v["forecast"]-replay[arm]["forecast"]).square().mean().sqrt().item()
        assert err<8e-5,(arm,err)
        record["results"][arm]=dict(weights=v["weights"],replay_rms=err,seconds_heads=v["seconds_heads"])
    record.update(input_sha256=hash_array(x[0].contiguous()),cache=reference["products"]["velocity_bank.pt"],
                  code=digest(Path(__file__)),true_future_used=False,new_confirmation_opened=0)
    write(path,record)
    print(record)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--rate",type=int,choices=(1,2),default=1)
    p.add_argument("--arm",choices=DEPLOY,default=DIRECT)
    p.add_argument("--smoke",type=Path)
    opt=p.parse_args()
    setup()
    if opt.smoke:
        smoke(opt.smoke,opt.seed)
    else:
        if opt.observed is None or opt.output is None:
            p.error("Provide the observed tensor and a new output path, or use --smoke.")
        x=torch.load(opt.observed,map_location="cpu",weights_only=True)
        v=infer(x,opt.rate,opt.seed,(opt.arm,))
        with opt.output.open("xb") as f:
            torch.save(v,f)
