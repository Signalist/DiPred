"""Issue a deployed residual state from one observed window and at most one Native draw."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from audit_coverage import write
from blend_data import load_issued, read_native
from blend_state_model import ARMS, StateReader, build
from context_data import SIGNED
from episode_data import Support
from fit_blend import OUT as FIT, SEEDS
from fit_coverage import SEED, load_head
from fit_dynamic import setup
from fit_history_action import NAME as HISTORY_NAME, OUT as HISTORY_FIT
from fit_phase import trusted
from fit_training_clock import ORDER, OUT as CLOCK
from history_basis import XOnlyCenter
from infer_clock import history_packet
from infer_staged_phase import pack
from kinematics_data import digest
from prepare_members import hash_array, issue
from revision_data import ReferenceIssue
from strict_motion import MOTION


def tensors(p, x, rate, history, native):
    q=p.features.phase
    return dict(x=x,rate=torch.tensor([rate]*len(x),dtype=torch.float32),h=history,n=native,
                signed=(q.support[SIGNED].sinh()*q.scale).cpu(),motion=(q.support[MOTION].sinh()*q.scale).cpu())


@torch.inference_mode()
def apply(fields,arm,seed):
    stage=480
    if arm==HISTORY_NAME:
        directory=HISTORY_FIT/str(seed)/"deployment"/"fit"
        kind="signed"
    else:
        directory=FIT/str(seed)/"deployment"/arm
        kind=arm
    p=build(fields)
    started=perf_counter()
    head=StateReader(p.full.shape[1]).cuda().eval()
    name=f"step{stage}.pt"
    trusted(directory,name)
    head.load_state_dict(torch.load(directory/name,map_location="cpu",weights_only=True))
    ids=torch.arange(len(p.centre),device=p.centre.device)
    y=torch.cat([head(p,j,kind)[0].cpu() for j in ids.split(12)])
    torch.cuda.synchronize()
    assert y.shape==p.centre.shape and y.isfinite().all()
    return dict(forecast=y,fixed_reference=p.centre.cpu(),seconds_head=perf_counter()-started,
                learned_weights=digest(directory/name),parameters=sum(v.numel() for v in head.parameters()))


@torch.inference_mode()
def infer(x, rate, seed, arm):
    if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not len(x) or not x.isfinite().all():
        raise ValueError("Expected finite physical observed velocities [N,2,20,32,64].")
    if rate not in (1,2) or seed not in SEEDS or arm not in (*ARMS,HISTORY_NAME):
        raise ValueError("Choose a registered cadence, seed and readout.")
    observed=x.float().contiguous().cpu()
    r=pd.DataFrame({"rate":[rate]*len(x)})
    torch.cuda.synchronize()
    start=perf_counter()
    aux=Support()
    history=history_packet(observed,r,XOnlyCenter(),aux)
    h=history.anchor.cpu()
    if arm==HISTORY_NAME:
        p=history
        n=h
        native_denoises=0
    else:
        fields,native_denoises=issue(observed,ReferenceIssue(),aux)
        assert native_denoises==4*len(x)
        fields["x"]=observed
        p=pack(r,fields)
        net=load_head(p,CLOCK/str(SEED)/ORDER[2],480)
        n=read_native(p,net)
    observed_inputs=tensors(p,observed,rate,h,n)
    torch.cuda.synchronize()
    packed=perf_counter()
    return dict(**apply(observed_inputs,arm,seed),history_endpoint=h,native_endpoint=n if native_denoises else None,
                native_denoises=native_denoises,seconds_prepare=packed-start,rate=rate,seed=seed,arm=arm)


def smoke(destination):
    if destination.exists():
        raise FileExistsError(destination)
    rows,raw,source=load_issued("source")
    j=int(rows.index[(rows.domain=="numerical_cylinder") & (rows.rate==2)][0])
    x=raw["x"][j:j+1]
    rate=int(rows.iloc[j].rate)
    signed=infer(x,rate,42,"signed")
    strict=infer(x,rate,42,HISTORY_NAME)
    fields={k:raw[k][j:j+1] for k in ("x","h","n","signed","motion","rate")}
    expected=apply(fields,"signed",42)
    gap=(signed["forecast"]-expected["forecast"]).square().mean().sqrt().item()
    assert gap<8e-5,(gap,rows.iloc[j].input_sha256)
    assert signed["native_denoises"]==4 and strict["native_denoises"]==0
    write(destination,dict(code=digest(Path(__file__)),cached_source=source,
                           input_sha256=hash_array(x[0].contiguous()),true_future_used=False,
                           live_cached_signed_rms=gap,new_native_denoises=4,new_confirmation_opened=0,
                           runs={r["arm"]:{k:v for k,v in r.items() if not torch.is_tensor(v)}
                                 for r in (signed,strict)}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("observed",type=Path,nargs="?")
    cli.add_argument("output",type=Path,nargs="?")
    cli.add_argument("--seed",choices=SEEDS,type=int,default=42)
    cli.add_argument("--rate",choices=(1,2),type=int,default=1)
    cli.add_argument("--arm",choices=(*ARMS,HISTORY_NAME),default="signed")
    cli.add_argument("--smoke",type=Path)
    args=cli.parse_args()
    setup()
    if args.smoke is not None:
        smoke(args.smoke)
    else:
        if args.observed is None or args.output is None:
            cli.error("Provide observed and output paths, or use --smoke.")
        x=torch.load(args.observed,map_location="cpu",weights_only=True)
        result=infer(x,args.rate,args.seed,args.arm)
        with args.output.open("xb") as file:
            torch.save(result,file)
