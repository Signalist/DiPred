"""Issue the clock-trained Native and strictly observed comparators independently."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from audit_coverage import write
from episode_data import Support
from fit_dynamic import setup
from fit_phase import trusted
from history_basis import XOnlyCenter
from infer_staged_phase import pack
from kinematics_data import digest
from prepare_initial_field import model_from
from prepare_members import hash_array, issue
from revision_data import Context, ReferenceIssue

from fit_coverage import DIRECT, SEED, frozen_inputs, load_head
from fit_training_clock import ORDER, OUT as NATIVE_FIT
from fit_wide_history import FIRST, FIRST_NATIVE_TEST, SCHEDULE, already_calibrated, observed_inputs, pure_views
from fit_history_clock import HISTORY_CLOCK, OUT as HISTORY_FIT
from issue_clock import load_clock

NATIVE_ARMS=tuple(ORDER.values())
HISTORY_ARMS=tuple(HISTORY_CLOCK.values())
SEEDS=(SEED,7,109)


@torch.inference_mode()
def finish(packet, checkpoint, seed, rate, started, pack_done, denoises, **extra):
    net=load_head(packet,checkpoint,480)
    torch.cuda.synchronize()
    ready=perf_counter()
    base=packet.anchor.cpu()
    ids=torch.arange(len(base),device=packet.anchor.device)
    forecast=torch.cat([net(packet,k,DIRECT)[0].cpu() for k in ids.split(12)])
    torch.cuda.synchronize()
    assert forecast.isfinite().all() and torch.equal(forecast[:,:,0],base[:,:,0])
    return dict(forecast=forecast,first_scalar=base,weights=digest(checkpoint/"step480.pt"),
                seed=seed,rate=rate,native_denoises=denoises,continuation_parameters=sum(p.numel() for p in net.parameters()),
                seconds_prepare=pack_done-started,seconds_head=perf_counter()-ready,**extra)


def history_packet(x, rows, h, aux):
    assert h.issue.native is None
    fields=observed_inputs(x,h,aux)
    views=pure_views(rows,fields,SCHEDULE/str(SEED))
    model=model_from(FIRST_NATIVE_TEST/str(SEED)/"history_only",views[-2].shape[1])
    trusted(FIRST,"scalar_profile.csv")
    coefficients=pd.read_csv(FIRST/"scalar_profile.csv").coefficient.to_numpy()
    return already_calibrated(views,model,coefficients)


@torch.inference_mode()
def infer(x, rate, seed, arm):
    if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not len(x) or not x.isfinite().all():
        raise ValueError("Expected finite physical observed velocity [N,2,20,32,64].")
    if rate not in (1,2) or seed not in SEEDS or arm not in (*NATIVE_ARMS,*HISTORY_ARMS):
        raise ValueError("Choose a registered cadence, fitted seed and fitted arm.")
    x=x.float().contiguous().cpu()
    rows=pd.DataFrame({"rate":[rate]*len(x)})
    aux=Support()
    if arm in HISTORY_ARMS:
        h=XOnlyCenter()
        torch.cuda.synchronize()
        started=perf_counter()
        packet=history_packet(x,rows,h,aux)
        torch.cuda.synchronize()
        return finish(packet,HISTORY_FIT/str(seed)/arm,seed,rate,started,perf_counter(),0,arm=arm)

    net=ReferenceIssue()
    torch.cuda.synchronize()
    started=perf_counter()
    fields,count=issue(x,net,aux)
    torch.cuda.synchronize()
    after_native=perf_counter()
    assert count==4*len(x)
    fields["x"]=x
    packet=pack(rows,fields)
    torch.cuda.synchronize()
    return finish(packet,NATIVE_FIT/str(seed)/arm,seed,rate,started,perf_counter(),count,
                  native=fields["native"],arm=arm,seconds_issue=after_native-started)


def smoke(destination,seed):
    if destination.exists():
        raise FileExistsError(destination)
    rows, values=load_clock()
    j=int(rows.index[rows.rate.eq(2)][0])
    selected=rows.iloc[[j]].reset_index(drop=True)
    raw={k:v[j:j+1] for k,v in values.items() if k!="y"}
    result={}
    issued=infer(raw["x"],2,seed,ORDER[2])
    fields=frozen_inputs(raw,Context(),XOnlyCenter(),Support())
    replay=pack(selected,fields)
    trusted(NATIVE_FIT/str(seed)/ORDER[2],"step480.pt")
    frozen=finish(replay,NATIVE_FIT/str(seed)/ORDER[2],seed,2,0.,0.,0)
    distance=(issued["forecast"]-frozen["forecast"]).square().mean().sqrt().item()
    assert distance<8e-5
    result[ORDER[2]]=dict({k:v for k,v in issued.items() if not torch.is_tensor(v)},live_cache_rms=distance)
    observed=infer(raw["x"],2,seed,HISTORY_CLOCK[2])
    assert observed["native_denoises"]==0
    result[HISTORY_CLOCK[2]]={k:v for k,v in observed.items() if not torch.is_tensor(v)}
    write(destination,dict(results=result,code=digest(Path(__file__)),input_sha256=hash_array(raw["x"][0].contiguous()),
                           true_future_used=False,new_native_denoises=issued["native_denoises"],
                           new_confirmation_opened=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("observed",type=Path,nargs="?")
    cli.add_argument("output",type=Path,nargs="?")
    cli.add_argument("--seed",type=int,choices=SEEDS,default=SEED)
    cli.add_argument("--rate",type=int,choices=(1,2),default=2)
    cli.add_argument("--arm",choices=(*NATIVE_ARMS,*HISTORY_ARMS),default=ORDER[2])
    cli.add_argument("--smoke",type=Path)
    opt=cli.parse_args()
    setup()
    if opt.smoke:
        smoke(opt.smoke,opt.seed)
    else:
        if opt.observed is None or opt.output is None:
            cli.error("Supply the observed tensor and a new output path, or use --smoke.")
        observed=torch.load(opt.observed,map_location="cpu",weights_only=True)
        value=infer(observed,opt.rate,opt.seed,opt.arm)
        with opt.output.open("xb") as f:
            torch.save(value,f)
